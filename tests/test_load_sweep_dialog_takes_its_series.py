"""The "HD/Pout vs Ra" dialog of the plot sweeps the stage of the panel:
the series the panel analyses (and the second tube of a pair made of two)
— not every series on the plot, whose curves of one Ug1 gathered by
their grid voltage are no curve. With nothing to draw it says why: the
reasons it left its points out for, else the reason the analysis gives
at the load of the panel. A third harmonic a row did not read is a gap,
and the THD of a row is its own.
"""
from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock

import pytest

from PySide6.QtWidgets import QDialog, QLabel, QWidget

from app import ra_sweep_dialog
from app.amplifier_report import dist_error_html, untrusted_reason_text
from app.amplifier_tab import AmplifierTab
from app.ra_sweep_dialog import why_no_ra_sweep
from i18n_setup import t
from lm19 import amplifier
from lm19.amp_engine import WARN_SWEEP_FEW_LEVELS, AmplifierEngine, AmpParams
from lm19.amplifier import sweeps
from lm19.amplifier.constants import (
    CIRCUIT_CF, CIRCUIT_PP, CIRCUIT_SE, CIRCUIT_SE_XFMR, DIST_ERR_BIAS_OUTSIDE,
    DIST_ERR_ANODE_BEYOND_SCAN, DIST_ERR_FEW_INTERSECTIONS, DIST_ERR_FOLLOWER_SPARSE, DIST_ERR_NO_REST_POINT,
    DIST_ERR_PP_NO_LEVEL_BETWEEN, HD_METHOD_5POINT, KEY_HD3_NOT_READ,
    SWEEP_FEW_LEVELS, SWEEP_SWING_HELD, UNTRUSTED_NOT_A_STAGE, UNTRUSTED_NOT_SOLVED,
)
from lm19.app_config import AppConfig
from lm19.constants import SOURCE_MEASUREMENTS
from tests._fixtures import calls_of
from tests._main_window import amplifier_of, idle_renderer

pytestmark = pytest.mark.usefixtures("qapp")


# ── module local constants ──
K_MA = 0.3
MU = 8.0
UB = 250.0
UA_STEP_V = 10.0
UA_TOP_V = 400.0
LOWEST, HIGHEST, STEP = -32.0, 0.0, 2.0
ANALYSED, OTHER, TUBE_B = 1, 2, 3
# a pair two volts below its highest level, a swing held to one step
PAIR_BIAS = -2.0
PAIR_SWING = 6.0
# a pair biased on a level well inside the levels
PAIR_ON_A_LEVEL = -20.0
OUTSIDE_BIAS = -40.0
# two screen levels: the level of the panel and another, scanned up to
# different anode voltages
SCREEN_V, OTHER_SCREEN_V = 250.0, 150.0
LEVEL_TOP_V = 300.0


def _ia(ua: float, ug1: float, scale: float = 1.0) -> float:
    return scale * K_MA * max(0.0, ug1 + ua / MU) ** 1.5


def _series(sid: int, scale: float = 1.0) -> List[Dict]:
    levels = int(round((HIGHEST - LOWEST) / STEP)) + 1
    return [{"ua": UA_STEP_V * (i + 1), "ug1": LOWEST + STEP * j,
             "ia": _ia(UA_STEP_V * (i + 1), LOWEST + STEP * j, scale),
             "series_id": sid}
            for j in range(levels) for i in range(int(UA_TOP_V / UA_STEP_V))]


class _Plot(QWidget):
    """A plot widget that keeps what it was asked to draw."""

    drawn: List[Dict] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__()

    def plot(self, x: List[float], y: List[float], **kwargs: Any) -> None:
        _Plot.drawn.append({"x": list(x), "y": list(y), **kwargs})

    def setLabel(self, *args: Any, **kwargs: Any) -> None:
        pass

    def showGrid(self, *args: Any, **kwargs: Any) -> None:
        pass

    def getAxis(self, *args: Any, **kwargs: Any) -> Any:
        return MagicMock()

    def addLegend(self, *args: Any, **kwargs: Any) -> None:
        pass

    def addItem(self, *args: Any, **kwargs: Any) -> None:
        pass


def _show(monkeypatch: pytest.MonkeyPatch, points: List[Dict],
          params: AmpParams, rows: Optional[List[Dict]] = None,
          left_out: Optional[List[str]] = None,
          plot_loads: Tuple[float, ...] = (),
          config: Optional[AppConfig] = None) -> Dict[str, Any]:
    """Open the dialog on ``points``; the sweeps answer ``rows`` (and
    ``left_out``) when given, else they run. Returns what was handed to the
    sweeps, the labels of the dialog, the curves drawn and the warning."""
    seen: Dict[str, Any] = {"labels": [], "warning": None, "handed": [],
                            "swing_at": [], "include": [], "told": []}
    _Plot.drawn = []

    class _Dialog(QDialog):
        def exec(self) -> int:
            seen["labels"] = [w.text() for w in self.findChildren(QLabel)]
            return 0

    def answer(real):
        def sweep(points_in: List[Dict], *args: Any, **kwargs: Any):
            seen["handed"].append((points_in, kwargs.get("points_b")))
            seen["swing_at"].append(kwargs.get("swing_at"))
            seen["include"].append(kwargs.get("include"))
            seen["told"].append((args, kwargs))
            if rows is None:
                return real(points_in, *args, **kwargs)
            kwargs.get("left_out", []).extend(left_out or [])
            return list(rows)
        return sweep

    from lm19 import amplifier
    monkeypatch.setattr(ra_sweep_dialog, "QDialog", _Dialog)
    monkeypatch.setattr(ra_sweep_dialog.pg, "PlotWidget", _Plot)
    monkeypatch.setattr(ra_sweep_dialog.QMessageBox, "warning",
                        lambda parent, title, text: seen.update(warning=text))
    monkeypatch.setattr(amplifier, "sweep_ra_pp", answer(amplifier.sweep_ra_pp))
    monkeypatch.setattr(amplifier, "sweep_ra", answer(amplifier.sweep_ra))
    ra_sweep_dialog.show_ra_sweep(None, points, params, config, plot_loads=plot_loads)
    return seen


def _stage(circuit: str = CIRCUIT_SE, **kw: Any) -> AmpParams:
    base = dict(circuit=circuit, ub=UB, ra=10.0, pp_raa=8.0,
                ug1_bias=-20.0, half_swing=4.0, series_id=ANALYSED)
    base.update(kw)
    return AmpParams(**base)


class TestTheSeriesOfThePanel:

    def test_a_single_tube_sweeps_its_series(self, monkeypatch) -> None:
        points = _series(ANALYSED) + _series(OTHER, scale=2.0)
        seen = _show(monkeypatch, points, _stage())
        assert seen["handed"]
        for handed, _b in seen["handed"]:
            assert {p["series_id"] for p in handed} == {ANALYSED}

    def test_a_pair_of_two_tubes_sweeps_both(self, monkeypatch) -> None:
        points = (_series(ANALYSED) + _series(OTHER, scale=2.0)
                  + _series(TUBE_B, scale=1.1))
        seen = _show(monkeypatch, points, _stage(
            CIRCUIT_PP, pp_matched=False, pp_tube_b_sid=TUBE_B))
        handed, points_b = seen["handed"][0]
        assert {p["series_id"] for p in handed} == {ANALYSED}
        assert {p["series_id"] for p in points_b} == {TUBE_B}

    def test_a_matched_pair_has_no_second_series(self, monkeypatch) -> None:
        points = _series(ANALYSED) + _series(TUBE_B, scale=1.1)
        seen = _show(monkeypatch, points, _stage(
            CIRCUIT_PP, pp_matched=True, pp_tube_b_sid=TUBE_B))
        assert seen["handed"][0][1] is None


class TestWhatTheSweepIsToldOfTheStage:

    @pytest.mark.parametrize("circuit, winding, load", [
        (CIRCUIT_SE, 0.31, 10.0), (CIRCUIT_SE_XFMR, 0.31, 10.0), (CIRCUIT_PP, 0.17, 8.0)])
    def test_its_winding_its_bias_and_the_load_its_swing_is_read_at(
            self, monkeypatch, circuit: str, winding: float, load: float) -> None:
        seen = _show(monkeypatch, _series(ANALYSED), _stage(circuit, ra_dc=0.31, pp_ra_dc=0.17))
        ((_args, told),) = seen["told"]
        assert {name: told[name] for name in ("ra_dc", "ug1_bias", "half_swing", "swing_at")} == {
            "ra_dc": winding, "ug1_bias": -20.0, "half_swing": 4.0, "swing_at": load}

    def test_the_loads_are_those_of_the_settings(self, monkeypatch) -> None:
        """Down to the least of them, and up to so many times the load of the
        panel - to the most of them at least."""
        config = AppConfig(ra_dialog_min_abs_kohm=2.0, ra_dialog_max_factor=1.5,
                           ra_dialog_max_abs_kohm=12.0, ra_dialog_steps=7)
        for load, most in ((4.0, 12.0), (10.0, 15.0)):
            seen = _show(monkeypatch, _series(ANALYSED), _stage(ra=load), config=config)
            (((supply, *ends), told),) = seen["told"]
            assert (supply, ends, told["steps"]) == (UB, [2.0, most], 7)


class TestTheDialogSweepsTheLoadsOfThePlot:
    """Its own grid read 3.4 kΩ beside the mark of the plot at 4.0 on the
    same curve: the loads of the load plot inside its range — the load of
    the panel among them — are swept too."""

    # the loads of a plot of the tab around the stage (Ra 10 kΩ): two
    # inside the range of the dialog (0.5…40 kΩ as shipped), one past
    # each end of it
    PLOT_LOADS = (0.3, 10.0, 25.3, 55.0)
    INSIDE = [10.0, 25.3]

    def test_those_inside_its_range(self, monkeypatch) -> None:
        seen = _show(monkeypatch, _series(ANALYSED), _stage(),
                     plot_loads=self.PLOT_LOADS)
        assert seen["include"] == [self.INSIDE]

    def test_the_plot_hands_them_to_the_sweep(self, monkeypatch) -> None:
        from lm19 import amplifier
        seen: Dict[str, Any] = {}
        monkeypatch.setattr(amplifier, "sweep_ra",
                            lambda *args, **kwargs: seen.update(kwargs) or [])
        monkeypatch.setattr(ra_sweep_dialog.QMessageBox, "warning", lambda *_a: None)
        ra_sweep_dialog.show_ra_sweep(None, _series(ANALYSED), _stage(half_swing=None),
                                      plot_loads=self.INSIDE)
        assert seen["include"] == self.INSIDE

    def test_the_window_hands_it_the_loads_of_the_plot(
            self, monkeypatch) -> None:
        params = _stage()
        handed: Dict[str, Any] = {}
        host = amplifier_of(plots=SimpleNamespace(
            renderer=idle_renderer(),
            show_ra_sweep=lambda parent, asked, plot_loads=():
            handed.update(params=asked, plot_loads=plot_loads)))
        monkeypatch.setattr(host.stage, "as_analysed", lambda: params)
        host.show_load_sweep()
        assert handed["params"] is params
        assert list(handed["plot_loads"]) == (
            host.stage.engine.load_plot_loads(params))
        assert params.ra in handed["plot_loads"]


def _refusal(reason: str) -> str:
    """The refusal of the dialog: it sweeps the measured curves, whatever
    the source of the panel, and says so with the reason."""
    return t("msg.Ra_sweep_empty_on_curves",
             method=t("plot.Wl_method_5point"), reason=reason)


class TestAnEmptySweepSaysWhy:

    def test_of_a_pair_it_is_looked_for_at_its_winding(self, monkeypatch) -> None:
        """Its rest point moves with the resistance of the winding, and what
        is wrong with it may."""
        asked = calls_of(monkeypatch, amplifier, "diagnose_pp_distortion")
        winding = 0.7
        why_no_ra_sweep(
            _stage(CIRCUIT_PP, pp_ra_dc=winding), _series(ANALYSED), None, 4.0, [])
        assert [(call["load_line"].ra_aa, call["load_line"].ra_dc)
                for call in asked] == [(8.0, winding)]

    def test_the_reasons_it_left_its_points_out_for(self, monkeypatch) -> None:
        reasons = [UNTRUSTED_NOT_SOLVED, UNTRUSTED_NOT_A_STAGE,
                   UNTRUSTED_NOT_SOLVED]
        seen = _show(monkeypatch, _series(ANALYSED), _stage(CIRCUIT_PP),
                     rows=[], left_out=reasons)
        assert seen["warning"] == _refusal(t(
            "msg.Ra_sweep_left_out", reasons="; ".join(
                untrusted_reason_text(r) for r in sorted(set(reasons)))))

    @pytest.mark.parametrize("left_out", [
        [SWEEP_FEW_LEVELS], [SWEEP_SWING_HELD, SWEEP_FEW_LEVELS], [SWEEP_SWING_HELD]])
    @pytest.mark.parametrize("stage, half_swing, why", [
        (dict(circuit=CIRCUIT_CF, cf_rk=10.0, cf_rl=20.0), 2.0, DIST_ERR_FOLLOWER_SPARSE),
        (dict(circuit=CIRCUIT_SE_XFMR, ub=390.0, ug1_bias=-28.0), 6.0, DIST_ERR_ANODE_BEYOND_SCAN)])
    def test_the_reason_of_the_stage_itself_goes_first(
            self, stage: Dict[str, Any], half_swing: float, why: str, left_out: List[str]) -> None:
        """A stage with nothing to read holds no swing either: "scan to a higher
        anode voltage, or fit a model" became "the curves do not hold the
        swing"."""
        params = _stage(**stage)
        said = why_no_ra_sweep(params, _series(ANALYSED), None, half_swing, left_out)
        assert t("amp.left_out_swing_held") not in said and t("plot.Wl_no_hd_sparse_data") not in said
        if why == DIST_ERR_FOLLOWER_SPARSE:
            assert said == dist_error_html(why)
        else:
            line = amplifier.build_stage_load_line(params.circuit, params.ub, params.ra, ra_dc=params.ra_dc)
            code, figures = amplifier.reason_of_the_stage(*amplifier.reason_on_curves(
                _series(ANALYSED), line, params.ug1_bias, half_swing), _series(ANALYSED), line, params.ug1_bias, half_swing)
            assert code == why and said == dist_error_html(code, figures)

    def test_a_pair_with_no_level_between(self, monkeypatch) -> None:
        """A pair a step below its highest level: no load of the sweep has
        figures, and the reason is the one the panel gives — not "too few
        crossings"."""
        seen = _show(monkeypatch, _series(ANALYSED), _stage(
            CIRCUIT_PP, ug1_bias=PAIR_BIAS, half_swing=PAIR_SWING))
        assert seen["warning"] == _refusal(
            dist_error_html(DIST_ERR_PP_NO_LEVEL_BETWEEN))

    def test_the_pair_is_asked_at_the_swing_of_the_panel(
            self, monkeypatch) -> None:
        """The reason is the one at the swing of the panel: on a level,
        ±one step holds no level between the bias and its ends, while
        the widest swing the levels allow holds several and reads."""
        seen = _show(monkeypatch, _series(ANALYSED), _stage(
            CIRCUIT_PP, ug1_bias=PAIR_ON_A_LEVEL, half_swing=STEP))
        assert seen["warning"] == _refusal(
            dist_error_html(DIST_ERR_PP_NO_LEVEL_BETWEEN))

    def test_a_single_tube_biased_past_the_levels(self, monkeypatch) -> None:
        """The reason the panel gives at its own bias, with the span of the
        levels the load line crosses, as the panel names it (every level of the
        scene)."""
        seen = _show(monkeypatch, _series(ANALYSED),
                     _stage(ug1_bias=OUTSIDE_BIAS), rows=[])
        assert seen["warning"] == _refusal(dist_error_html(
            DIST_ERR_BIAS_OUTSIDE,
            {"lo": LOWEST, "hi": HIGHEST, "bias": OUTSIDE_BIAS}))

    def test_the_reason_is_read_at_the_screen_level_of_the_panel(
            self, monkeypatch) -> None:
        """Two screen levels: at the level of the panel the line crosses
        two curves, scanned up to a lower anode voltage; read on every
        level together it crosses many — the reason and the reach of the
        scan are those of the panel's level."""
        level = [dict(p, ug2=SCREEN_V) for p in _series(ANALYSED)
                 if p["ug1"] >= HIGHEST - STEP and p["ua"] <= LEVEL_TOP_V]
        other = [dict(p, ug2=OTHER_SCREEN_V) for p in _series(ANALYSED)]
        seen = _show(monkeypatch, level + other, _stage(
            ug1_bias=HIGHEST - STEP / 2, half_swing=0.0,
            ug2_filter=SCREEN_V), rows=[])
        assert seen["warning"] == _refusal(dist_error_html(
            DIST_ERR_FEW_INTERSECTIONS,
            {"n": "2", "ua_max": f"{LEVEL_TOP_V:.0f}"}))

    def test_a_transformer_stage_without_a_rest_point_says_so(
            self, monkeypatch) -> None:
        """The curve of the bias was ended after its first point: the
        measured curves give no rest point — the reason the panel gives,
        not "too few crossings" of a line that does not exist."""
        points = [p for p in _series(ANALYSED)
                  if p["ug1"] != HIGHEST or p["ua"] == UA_STEP_V]
        params = _stage(CIRCUIT_SE_XFMR, ug1_bias=HIGHEST, half_swing=0.0)
        seen = _show(monkeypatch, points, params, rows=[])
        assert seen["warning"] == _refusal(
            dist_error_html(DIST_ERR_NO_REST_POINT))
        # the panel says the same at the load of the panel
        engine = AmplifierEngine()
        engine.set_data(points, series_labels={}, srk=None, is_triode=True,
                        series_models=None)
        sr = engine.analyze(dataclasses.replace(
            params, sources=[SOURCE_MEASUREMENTS],
            hd_method=HD_METHOD_5POINT)).per_source[SOURCE_MEASUREMENTS]
        assert sr.dist_error == DIST_ERR_NO_REST_POINT

    def test_too_few_curves_say_how_many_and_how_far_up(
            self, monkeypatch) -> None:
        """Two curves: the line of the panel crosses both, too few for a
        figure — the reason says how many and how far up the anode they
        were scanned, as the panel says it."""
        two = [p for p in _series(ANALYSED) if p["ug1"] >= HIGHEST - STEP]
        seen = _show(monkeypatch, two, _stage(ug1_bias=HIGHEST - STEP / 2,
                                              half_swing=0.0), rows=[])
        assert seen["warning"] == _refusal(dist_error_html(
            DIST_ERR_FEW_INTERSECTIONS,
            {"n": "2", "ua_max": f"{UA_TOP_V:.0f}"}))


class TestEveryLoadIsARowOrHasItsReason:
    """Of 81 loads 22 were drawn, 57 left out, and two were gone without a
    word: the curves hold the swing there, and the method reads nothing."""

    # a scan that a limit of the power has cut short, curve by curve
    CUT = [p for p in _series(ANALYSED) if p["ua"] * p["ia"] <= 4000.0 and p["ua"] <= 300.0]
    STAGE = dict(ub=200.0, ug1_bias=-10.0, half_swing=2.0, ra=7.0, ra_dc=0.05)

    @pytest.mark.parametrize("circuit, swing, count", [
        (CIRCUIT_SE, 4.0, 12), (CIRCUIT_PP, 4.0, 11), (CIRCUIT_CF, 20.0, 12)])
    def test_in_the_dialog(self, circuit: str, swing: float, count: int) -> None:
        sweep = ra_sweep_dialog._Sweep.of(
            _series(ANALYSED), _stage(circuit, cf_rk=10.0, cf_rl=9.6, half_swing=swing))
        # (between two of them a load of the plot, or that of the follower itself)
        sweep.run(ra_sweep_dialog._Range(2.0, 12.0, 11), (5.5,))
        assert sweep.rows and len(sweep.rows) + len(sweep.left_out) == count

    def test_one_the_method_reads_nothing_at_too(self) -> None:
        sweep = ra_sweep_dialog._Sweep.of(self.CUT, _stage(CIRCUIT_SE_XFMR, **self.STAGE))
        sweep.run(ra_sweep_dialog._Range(2.0, 12.0, 11), ())
        assert sweep.rows and len(sweep.rows) + len(sweep.left_out) == 11
        assert set(sweep.left_out) > {SWEEP_FEW_LEVELS}

    def test_and_on_the_plot_of_the_panel(self) -> None:
        engine = AmplifierEngine()
        engine.set_data(self.CUT, series_labels={}, srk=None, is_triode=True, series_models=None)
        params = _stage(CIRCUIT_SE_XFMR, sources=[SOURCE_MEASUREMENTS], hd_method=HD_METHOD_5POINT, **self.STAGE)
        found = engine.analyze(params).per_source[SOURCE_MEASUREMENTS]
        assert found.sweep_ra and SWEEP_FEW_LEVELS in found.ra_left_out and found.ra_unread == 0
        assert len(found.sweep_ra) + len(found.ra_left_out) == len(engine.load_plot_loads(params))
        assert {"code": WARN_SWEEP_FEW_LEVELS, "n": (found.ra_left_out + found.amp_left_out).count(SWEEP_FEW_LEVELS)
                } in found.warnings

    @pytest.mark.parametrize("reads_from, told", [(5.0, 3), (99.0, 0)])
    def test_of_a_pair(self, monkeypatch, reads_from: float, told: int) -> None:
        """Where no load has figures the reason is that of the stage."""
        read = sweeps.pp_distortion
        monkeypatch.setattr(sweeps, "pp_distortion", lambda points, line, *a, **k: (
            read(points, line, *a, **k) if line.ra_aa >= reads_from else None))
        left_out: List[str] = []
        rows = amplifier.sweep_ra_pp(_series(ANALYSED), 250.0, 2.0, 12.0, -12.0, half_swing=4.0, steps=11,
                                     left_out=left_out)
        assert bool(rows) == bool(told) and left_out.count(SWEEP_FEW_LEVELS) == told


class TestWhatTheDialogDraws:

    _ROWS = [{"ra": 4.0, "hd2": 2.0, "hd3": None, "thd": 2.0,
              "pout_mw": 3000.0, KEY_HD3_NOT_READ: True, "half_swing": 4.0},
             {"ra": 8.0, "hd2": 1.0, "hd3": 1.5, "thd": math.hypot(1.0, 1.5),
              "pout_mw": 4000.0, KEY_HD3_NOT_READ: False, "half_swing": 4.0}]

    def test_a_harmonic_has_the_colour_the_amplifier_tab_gives_it(self, monkeypatch) -> None:
        """HD3 was blue in the one window and green in the other."""
        engine = AmplifierEngine()
        engine.set_data(_series(ANALYSED), series_labels={}, srk=None, is_triode=True, series_models=None)
        tab = AmplifierTab()
        tab.render(engine.analyze(_stage(sources=[SOURCE_MEASUREMENTS], hd_method=HD_METHOD_5POINT, pa_max=1000.0)))
        there = {curve.name(): curve.opts["pen"].color().name()
                 for curve in tab.hd_ra_plot.listDataItems() if curve.opts["pen"] is not None}
        tab.deleteLater()
        _show(monkeypatch, _series(ANALYSED), _stage(), rows=self._ROWS)
        here = {curve["name"]: curve["pen"].color().name() for curve in _Plot.drawn if curve.get("name") in there}
        assert set(here) == {t("amp.legend_hd2"), t("amp.legend_hd3"), t("amp.legend_thd")}
        assert here == {name: there[name] for name in here} and len(set(here.values())) == 3

    def test_an_unread_third_harmonic_is_a_gap(self, monkeypatch) -> None:
        _show(monkeypatch, _series(ANALYSED), _stage(), rows=self._ROWS)
        hd3 = next(c for c in _Plot.drawn
                   if c.get("name") == t("amp.legend_hd3"))
        assert math.isnan(hd3["y"][0]) and hd3["y"][1] == 1.5
        assert hd3.get("connect") == "finite"
        thd = next(c for c in _Plot.drawn
                   if c.get("name") == t("amp.legend_thd"))
        assert thd["y"] == [row["thd"] for row in self._ROWS]

    @pytest.mark.parametrize("unread_thd, marked", [(0.5, True),
                                                    (2.0, False)])
    def test_the_least_thd_is_marked_when_it_is_the_second_alone(
            self, monkeypatch, unread_thd: float, marked: bool) -> None:
        """The line of the least THD marks a THD that is the second
        harmonic alone — the row without its third — and only such."""
        rows = [dict(self._ROWS[0], hd2=unread_thd, thd=unread_thd),
                self._ROWS[1]]
        seen = _show(monkeypatch, _series(ANALYSED), _stage(), rows=rows)
        assert any(t("amp.thd_hd2_only") in label
                   for label in seen["labels"]) is marked
        if marked:
            # after the unit of the figure
            assert any(f"THD={unread_thd:.2f}%{t('amp.thd_hd2_only')}"
                       in label for label in seen["labels"])

    @pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_PP])
    def test_the_sweeps_hold_the_swing_of_the_panel_load(
            self, monkeypatch, circuit: str) -> None:
        """With the swing on auto, the sweep holds the swing the stage
        reads at the load of the panel (Ra, or Ra_aa of a pair)."""
        params = _stage(circuit, half_swing=0.0)
        seen = _show(monkeypatch, _series(ANALYSED), params, rows=self._ROWS)
        load = params.pp_raa if circuit == CIRCUIT_PP else params.ra
        assert seen["swing_at"] == [load]

    @pytest.mark.parametrize("thds, pouts, least_edge, most_edge", [
        ((2.0, 1.0, 1.5), (300.0, 500.0, 400.0), False, False),
        ((2.0, 1.5, 1.0), (300.0, 500.0, 400.0), True, False),
        ((2.0, 1.0, 1.5), (300.0, 400.0, 500.0), False, True)])
    def test_an_extreme_at_the_end_of_the_drawn_loads_says_so(
            self, monkeypatch, thds: Tuple[float, ...],
            pouts: Tuple[float, ...], least_edge: bool,
            most_edge: bool) -> None:
        rows = [{"ra": ra, "hd2": thd, "hd3": 0.1, "thd": thd,
                 "pout_mw": pout, KEY_HD3_NOT_READ: False, "half_swing": 4.0}
                for ra, thd, pout in zip((4.0, 6.0, 8.0), thds, pouts)]
        seen = _show(monkeypatch, _series(ANALYSED), _stage(), rows=rows)
        info = next(label for label in seen["labels"] if "|" in label)
        least, most = info.split("|")
        mark = t("amp.sweep_extreme_at_edge")
        assert (mark in least) is least_edge
        assert (mark in most) is most_edge

    def test_points_left_out_are_said(self, monkeypatch) -> None:
        seen = _show(monkeypatch, _series(ANALYSED), _stage(),
                     rows=self._ROWS, left_out=[UNTRUSTED_NOT_SOLVED] * 2)
        assert t("plot.Ra_sweep_loads_left_out", n=2,
                 reason=untrusted_reason_text(UNTRUSTED_NOT_SOLVED)) in seen["labels"]

    def test_nothing_is_said_when_nothing_was_left_out(self,
                                                       monkeypatch) -> None:
        seen = _show(monkeypatch, _series(ANALYSED), _stage(),
                     rows=self._ROWS * 100)       # (every load has its row)
        assert not any(t("plot.Ra_sweep_loads_left_out", n=0, reason="")[:12] in label
                       for label in seen["labels"])
