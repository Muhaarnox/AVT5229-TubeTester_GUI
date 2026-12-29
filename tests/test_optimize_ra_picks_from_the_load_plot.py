""""Optimize Ra" picks the least THD of the load plot of the panel.

The load plot of the amplifier tab is the engine's load sweep of the
stage: its source, the method and the swing of the figures of the panel,
the stage as the engine builds it. A sweep of the button's own — 5-point
whatever the method of the panel, at a swing read anew at the load of the
panel — set another minimum than the plot draws (DFT: 7.1 kΩ on the plot,
9.0 by the button) and refused where the panel and the plot compute (a
model at the edge of the measured levels, ±3 V). The button takes the
engine's sweep over its own loads (``AmplifierEngine.load_sweep``), the
load of the panel among them: left between two nodes, a second press moved
off the load the first found to a worse one. An empty sweep says the
panel's own reason; a least THD at the end of the swept loads is said in
the status line, and the note leaves with the stage it was said of — the
screen level of the window included, the fields the panel only shows not.
The loads swept are loads the field can hold, each once: the one found between
two of its steps was set as the step beside it, at figures nobody had read. The
two factors of the config bound them in either order.
"""
from __future__ import annotations

import dataclasses
import math
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

import pytest

import pyqtgraph as pg
from PySide6.QtWidgets import QLabel

import app.main_window as main_window
import lm19.amp_engine as amp_engine
from app.amp_control_panel import OPT_RA_UNAVAILABLE_TIPS, AmpControlPanel
from app.amplifier_report import (
    METHOD_LABEL_KEYS, dist_error_html, method_label,
)
from app.amp_plots import (
    _NOTE_ABOVE_POINT, _NOTE_BELOW_POINT, _NOTE_LEFT_OF_POINT, _NOTE_RIGHT_OF_POINT,
)
from app.amplifier_tab import AmplifierTab, source_label
from app.amplifier_controller import AmplifierController
from app.status_line import StatusLine
from i18n_setup import available_locales, t, translator_for
from lm19.amp_engine import (
    _LOAD_SWEPT_CIRCUITS, DEFAULT_HALF_SWING_V, WARN_SWEEP_SWING_HELD,
    AmplifierEngine, AmpParams, AnalysisResult, SourceResult,
    resolve_hd_method,
)
from lm19.amplifier import sweep_ra, swept_loads
from lm19.amplifier.constants import (
    CIRCUIT_CF, CIRCUIT_PP, CIRCUIT_SE, CIRCUIT_SE_XFMR, CIRCUITS,
    DIST_ERR_ANODE_BEYOND_SCAN,
    DIST_ERR_NO_REST_POINT, DIST_ERR_STAGE_NEEDS_MODEL, HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV, HD_METHOD_DFT, SWEEP_SWING_HELD,
)
from lm19.amplifier.sweeps import LOAD_DECIMALS
from lm19.app_config import AppConfig
from lm19.constants import MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS
from lm19.label_formats import as_set
from app.status_line import ABOUT_THE_LOAD
from tests._fixtures import calls_of
from tests._main_window import window_of_tools
from tests._plots import show_the_sweep

pytestmark = pytest.mark.usefixtures("qapp")


# ── module local constants ──
# a three-halves-power triode: Ia = K (Ug1 + Ua/mu)^1.5 (mA, V), scanned
# on 2 V levels, each curve ended at the anode dissipation
K_MA = 0.3
MU = 8.0
UB = 250.0
UA_STEP_V = 10.0
UA_TOP_V = 400.0
LOWEST, HIGHEST, STEP = -32.0, 0.0, 2.0
PA_CUT_W = 1.5
MW_PER_W = 1000.0
BIAS = -20.0
SWING = 10.0
RA_PANEL = 10.0
# a load at which the stage has no figures on auto (the hot curves end
# before the line reaches them)
RA_NONE = 3.0
# a swing of three levels: too few for Chebyshev at any load, enough for
# the 5-point method the panel falls back to
FEW_LEVELS_SWING = STEP
# a load sweep of the scene (its lightest loads do not hold the swing) and
# a load between two of its nodes that holds it
SWEPT_FROM, SWEPT_TO, SWEPT_STEPS = 2.0, 40.0, 20
BETWEEN_NODES = 25.3
# the loads of the button in the quick pins
QUICK_STEPS = 20
# the screen levels of the window
SCREEN_LEVEL, OTHER_SCREEN_LEVEL = 250.0, 200.0
# what the panel only shows or limits by: no load sweep is computed from
# these fields, and the note of the button stays when they change — said
# here, not read off the window, or the pin would agree with any list
SHOWN_ONLY_FIELDS = frozenset({"show_hd45", "show_gzp", "pa_max", "pg2_max", "pa_max_b", "pg2_max_b",
                               "ug2_asked"})
# a message written after a note
LATER = "a later message"
# EL84 on its model: the supply and the load of the panel
EL84_UB = 300.0
EL84_RA = 5.0
# EL84 on its curves, a transformer stage, the button pressed from 1 kΩ:
# without the load of the panel among the loads of the second press, its
# least THD is worse than the load the first press found
CREEP = dict(circuit=CIRCUIT_SE_XFMR, ub=150.0, ra=1.0, ra_dc=0.1,
             ug1_bias=-9.0, half_swing=2.0, hd_method=HD_METHOD_5POINT,
             series_id=0, sources=[SOURCE_MEASUREMENTS])
# the triode of the scene at a stage whose line crosses two curves at the
# load of the panel (the hot ones end before it reaches them), while the
# lighter loads of the load plot cross enough at the swing set
FEW_UB, FEW_RA, FEW_BIAS, FEW_SWING = 300.0, 5.0, -16.0, 2.0
# a range of the button set below the load of the panel, and a load of
# the panel that holds the swing of the scene (the lighter ones do not)
AWAY_MAX_FACTOR = 0.8
HOLDING_RA = 12.0
# a load of a voltage stage above the upper absolute limit of the plot
ABOVE_THE_PLOT_RA = 150.0
# the widths of a character of a script that sets no space between words
WIDE_CHARACTERS = ("W", "F")
# the screen voltage a user gives a series whose points read none
GIVEN_UG2 = 300.0
# the cathode and the external load of a follower of the scene
FOLLOWER_RK, FOLLOWER_RL = 10.0, 22.0
# a load of the panel whose even grid falls between the steps of its field
UNEVEN_RA = 17.13


def _points() -> List[Dict]:
    levels = int(round((HIGHEST - LOWEST) / STEP)) + 1
    points = []
    for j in range(levels):
        ug1 = LOWEST + STEP * j
        for i in range(int(UA_TOP_V / UA_STEP_V)):
            ua = UA_STEP_V * (i + 1)
            ia = K_MA * max(0.0, ug1 + ua / MU) ** 1.5
            if ua * ia <= PA_CUT_W * MW_PER_W:
                points.append({"ua": ua, "ug1": ug1, "ia": ia,
                               "series_id": 0})
    return points


def _engine() -> AmplifierEngine:
    """The engine with the triode of the scene."""
    engine = AmplifierEngine()
    engine.set_data(_points(), series_labels={}, srk=None, is_triode=True,
                    series_models=None)
    return engine


def _engine_with_screens() -> AmplifierEngine:
    """The engine with a tube measured at both screen levels of the window."""
    engine = AmplifierEngine()
    engine.set_data([dict(p, ug2=level, ig2=1.0) for p in _points()
                     for level in (SCREEN_LEVEL, OTHER_SCREEN_LEVEL)],
                    series_labels={}, srk=None, is_triode=False, series_models=None)
    return engine


def _el84_points(el84: Tuple[object, List[Dict]],
                 with_screen: bool = True) -> List[Dict]:
    """The curves of EL84; ``with_screen`` False — points that read no
    screen."""
    _model, points = el84
    if not with_screen:
        points = [{key: value for key, value in point.items()
                   if key not in ("ug2", "ig2")} for point in points]
    return [dict(point, series_id=0) for point in points]


def _el84_engine(el84: Tuple[object, List[Dict]],
                 with_screen: bool = True) -> AmplifierEngine:
    """EL84 on its curves and the model fitted to them, in a series of
    its own."""
    engine = AmplifierEngine()
    engine.set_data(_el84_points(el84, with_screen), series_labels={},
                    srk=None, is_triode=False, series_models={1: el84[0]},
                    series_model_parents={1: 0})
    return engine


def _top_level(el84: Tuple[object, List[Dict]]) -> float:
    return max(point["ug1"] for point in el84[1])


def _middle_level(el84: Tuple[object, List[Dict]]) -> float:
    levels = [point["ug1"] for point in el84[1]]
    return (min(levels) + max(levels)) / 2.0


def _el84_stage(ug1_bias: float, method: str) -> AmpParams:
    return AmpParams(circuit=CIRCUIT_SE, ub=EL84_UB, ra=EL84_RA,
                     ug1_bias=ug1_bias, half_swing=0.0, hd_method=method,
                     series_id=0, sources=[MODEL_TYPE_KOREN])


def _base(**kw: Any) -> AmpParams:
    params: Dict[str, Any] = dict(circuit=CIRCUIT_SE, ub=UB, ra=RA_PANEL,
                                  ug1_bias=BIAS, half_swing=SWING,
                                  series_id=0)
    params.update(kw)
    return AmpParams(**params)


def _host(monkeypatch: pytest.MonkeyPatch, params: AmpParams,
          engine: Optional[AmplifierEngine] = None, sweep: Any = None,
          ug2_filter: Optional[float] = None) -> AmplifierController:
    """The amplifier tab of a window with the engine and the panel of the
    scene; ``sweep`` — the load sweep of the engine answers as told (it runs
    when None). ``status_label`` — where its status line stands."""
    if sweep is not None:
        monkeypatch.setattr(amp_engine, "sweep_ra", sweep)
    label = QLabel()
    host = window_of_tools(
        engine or _engine(), params, screen=ug2_filter, status=StatusLine(label),
        config=dataclasses.replace(AppConfig(), amp_opt_ra_steps=QUICK_STEPS))
    host.status_label = label
    return host


def _rows(thds: Tuple[float, ...]) -> List[Dict]:
    return [{"ra": 4.0 + 2.0 * i, "thd": thd, "hd2": thd, "hd3": 0.1,
             "pout_mw": 100.0} for i, thd in enumerate(thds)]


def _said(monkeypatch: pytest.MonkeyPatch) -> Dict[str, str]:
    said: Dict[str, str] = {}
    monkeypatch.setattr(main_window.QMessageBox, "warning",
                        lambda parent, title, text: said.update(
                            title=title, text=text))
    return said


def _refused(reason: str) -> Dict[str, str]:
    return {"title": t("amp.opt_ra"),
            "text": t("msg.Ra_sweep_empty", reason=reason)}


def _tab_range(params: AmpParams) -> Dict[str, Any]:
    """The loads of the load plot of the panel: its factors of the load of
    the panel within its absolute limits, stretched to that load where a
    limit stops short of it, and the load itself among them."""
    low = max(params.ra_min_abs, params.ra * params.ra_min_factor)
    high = min(params.ra_max_abs, params.ra * params.ra_max_factor)
    return dict(ra_min=min(low, params.ra), ra_max=max(high, params.ra),
                steps=params.ra_steps, include=(params.ra,))


def _plot_loads_taken(params: AmpParams, cfg: AppConfig) -> List[float]:
    """The loads of the plot of the tab inside the factors of the
    button."""
    low = params.ra * cfg.amp_opt_ra_min_factor
    high = params.ra * cfg.amp_opt_ra_max_factor
    return [load for load in swept_loads(**_tab_range(params))
            if low <= load <= high]


def _least_at(best: float) -> Any:
    """A load sweep whose least THD stands at ``best``, read at the loads
    the sweep is asked for."""
    def sweep(points: List[Dict], ub: float, **kwargs: Any) -> List[Dict]:
        loads = swept_loads(kwargs["ra_min"], kwargs["ra_max"],
                            kwargs["steps"], kwargs["include"])
        return [{"ra": ra, "thd": 1.0 + abs(ra - best), "hd2": 1.0,
                 "hd3": 0.1, "pout_mw": 100.0} for ra in loads]
    return sweep


def _another(value: object) -> object:
    """A value of the same kind as ``value``, other than it."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return value + 1
    if isinstance(value, str):
        return value + "-another"
    if isinstance(value, list):
        return value + ["another"]
    if value is None:
        return 1.0
    raise TypeError(f"no other value of {value!r} in the pin")


class TestTheEngineSweepsTheLoadPlot:
    """``load_sweep`` is the load plot of the panel over the loads asked
    for: where the loads are those of the plot, the rows are its rows."""

    @staticmethod
    def _same_rows(engine: AmplifierEngine, params: AmpParams,
                   source: str) -> None:
        tab = engine.analyze(params).per_source[source].sweep_ra
        sweep = engine.load_sweep(params, **_tab_range(params))
        assert tab
        assert sweep.rows == tab
        assert sweep.method == resolve_hd_method(params.hd_method, source)

    @pytest.mark.parametrize("swing", [SWING, 0.0])
    @pytest.mark.parametrize("method", [HD_METHOD_5POINT,
                                        HD_METHOD_CHEBYSHEV])
    def test_on_the_curves(self, method: str, swing: float) -> None:
        self._same_rows(_engine(), _base(
            hd_method=method, half_swing=swing,
            sources=[SOURCE_MEASUREMENTS]), SOURCE_MEASUREMENTS)

    @pytest.mark.parametrize("method", [HD_METHOD_DFT, HD_METHOD_5POINT,
                                        HD_METHOD_CHEBYSHEV])
    def test_on_the_model(self, el84, method: str) -> None:
        params = dataclasses.replace(
            _el84_stage(_middle_level(el84), method), ug2_filter=SCREEN_LEVEL)
        self._same_rows(_el84_engine(el84), params, MODEL_TYPE_KOREN)

    def test_on_auto_it_holds_the_swing_of_the_panel(self, el84) -> None:
        """A model at the edge of the measured levels: the panel reads its
        DFT at the swing a model is run at where the levels leave no
        room; so are the rows (read anew at the load of the panel by
        5-point, there was none)."""
        params = dataclasses.replace(
            _el84_stage(_top_level(el84), HD_METHOD_DFT),
            ug2_filter=SCREEN_LEVEL)
        engine = _el84_engine(el84)
        panel = engine.analyze(params).per_source[MODEL_TYPE_KOREN].dist
        assert panel["half_swing"] == DEFAULT_HALF_SWING_V
        sweep = engine.load_sweep(params, ra_min=SWEPT_FROM,
                                  ra_max=SWEPT_TO, steps=SWEPT_STEPS)
        assert sweep.rows
        assert {row["half_swing"] for row in sweep.rows} == {
            panel["half_swing"]}

    def test_the_load_asked_for_is_among_the_swept(self) -> None:
        loads = [row["ra"] for row in _engine().load_sweep(
            _base(hd_method=HD_METHOD_5POINT),
            ra_min=SWEPT_FROM, ra_max=SWEPT_TO, steps=SWEPT_STEPS,
            include=(BETWEEN_NODES,)).rows]
        assert BETWEEN_NODES in loads
        assert loads == sorted(loads)

    def test_the_load_plot_reads_its_loads(self) -> None:
        """The rows of the plot stand at the loads the engine names for it
        — those a tool sweeps to keep up with its marks — the load of the
        panel among them."""
        params = _base(ra=HOLDING_RA, hd_method=HD_METHOD_5POINT,
                       sources=[SOURCE_MEASUREMENTS])
        engine = _engine()
        loads = engine.load_plot_loads(params)
        assert loads == swept_loads(**_tab_range(params))
        rows = engine.analyze(params).per_source[SOURCE_MEASUREMENTS].sweep_ra
        drawn = [row["ra"] for row in rows]
        assert drawn and set(drawn) <= set(loads)
        # the scene: the load of the panel is no node of the even loads
        span = _tab_range(params)
        assert HOLDING_RA in drawn and HOLDING_RA not in swept_loads(
            span["ra_min"], span["ra_max"], span["steps"])

    def test_the_two_ends_of_its_range_stand_in_either_order(self) -> None:
        params = _base()
        turned = dataclasses.replace(
            params, ra_min_factor=params.ra_max_factor, ra_max_factor=params.ra_min_factor,
            ra_min_abs=params.ra_max_abs, ra_max_abs=params.ra_min_abs)
        assert _engine().load_plot_loads(turned) == _engine().load_plot_loads(params)

    def test_the_rows_of_the_plot_reach_a_load_past_its_limit(self) -> None:
        """The curve the tab draws, not only the loads named for it: a
        voltage stage above the upper absolute limit of the plot has its
        rows on the loads that run evenly to its own."""
        params = _base(ra=ABOVE_THE_PLOT_RA, hd_method=HD_METHOD_5POINT,
                       sources=[SOURCE_MEASUREMENTS])
        engine = _engine()
        loads = engine.load_plot_loads(params)
        rows = engine.analyze(params).per_source[SOURCE_MEASUREMENTS].sweep_ra
        drawn = [row["ra"] for row in rows]
        assert drawn and set(drawn) <= set(loads)
        assert ABOVE_THE_PLOT_RA in drawn
        # the scene: the load of the panel stands past the upper limit
        assert ABOVE_THE_PLOT_RA > params.ra_max_abs

    @pytest.mark.parametrize("ra, end", [(150.0, -1), (0.3, 0)])
    def test_the_plot_runs_evenly_to_a_load_past_its_limits(
            self, ra: float, end: int) -> None:
        """A voltage stage above the upper absolute limit of the plot (and
        a load below the lower one): its loads run evenly to the load of
        the panel — they stopped at the limit, the line of that load
        standing apart."""
        params = _base(ra=ra)
        loads = _engine().load_plot_loads(params)
        assert loads == swept_loads(**_tab_range(params))
        assert loads[end] == pytest.approx(ra)
        assert len(loads) == params.ra_steps
        # (each where the field of a load can stand: a step of it either way)
        even = (loads[-1] - loads[0]) / (params.ra_steps - 1)
        assert max(b - a for a, b in zip(loads, loads[1:])) == pytest.approx(
            even, abs=1.01 * 10.0 ** -LOAD_DECIMALS)

    @pytest.mark.parametrize("circuit",
                             sorted(CIRCUITS - _LOAD_SWEPT_CIRCUITS))
    def test_a_stage_without_the_load_of_one_tube_has_no_plot_loads(
            self, circuit: str) -> None:
        assert _engine().load_plot_loads(_base(circuit=circuit)) == []

    @pytest.mark.parametrize("circuit",
                             sorted(CIRCUITS - _LOAD_SWEPT_CIRCUITS))
    def test_a_stage_without_the_load_of_one_tube_is_not_swept(
            self, circuit: str) -> None:
        with pytest.raises(ValueError):
            _engine().load_sweep(_base(circuit=circuit), ra_min=SWEPT_FROM,
                                 ra_max=SWEPT_TO, steps=SWEPT_STEPS)

    def test_the_button_is_offered_where_the_engine_sweeps(self) -> None:
        assert _LOAD_SWEPT_CIRCUITS == CIRCUITS - set(OPT_RA_UNAVAILABLE_TIPS)

    def test_a_source_asking_for_the_screen_voltage_says_so(
            self, el84) -> None:
        sweep = _el84_engine(el84, with_screen=False).load_sweep(
            _el84_stage(_middle_level(el84), HD_METHOD_DFT),
            ra_min=SWEPT_FROM, ra_max=SWEPT_TO, steps=SWEPT_STEPS)
        assert sweep.needs_ug2
        assert sweep.rows == []

    @pytest.mark.parametrize("method, rows", [(HD_METHOD_5POINT, True),
                                              (HD_METHOD_CHEBYSHEV, False)])
    def test_too_few_crossings_at_the_load_of_the_panel_at_a_swing_set(
            self, method: str, rows: bool) -> None:
        """At a swing set the load plot reads the loads that have figures
        also where the load of the panel crosses too few curves — as the
        tools' sweep does, by the method of the panel (the plot was empty
        beside a dialog and a button that swept them; Chebyshev reads no
        load at a swing of three levels). On auto there is no swing to
        hold: no rows."""
        params = _base(ub=FEW_UB, ra=FEW_RA, ug1_bias=FEW_BIAS,
                       half_swing=FEW_SWING, hd_method=method)
        engine = _engine()
        sr = engine.analyze(params).per_source[SOURCE_MEASUREMENTS]
        assert sr.dist is None
        assert sr.dist_error == DIST_ERR_ANODE_BEYOND_SCAN
        tool = engine.load_sweep(params, **_tab_range(params))
        assert sr.sweep_ra == tool.rows
        assert bool(sr.sweep_ra) is rows
        auto = dataclasses.replace(params, half_swing=0.0)
        assert engine.analyze(auto).per_source[
            SOURCE_MEASUREMENTS].sweep_ra == []

    def test_a_follower_has_no_load_plot(self) -> None:
        """A cathode follower has no anode load of one tube: no load plot
        at a swing set — on the measured curves a sweep there would draw
        the curve of a plain resistive stage."""
        sr = _engine().analyze(_base(
            circuit=CIRCUIT_CF, cf_rk=FOLLOWER_RK, cf_rl=FOLLOWER_RL,
            hd_method=HD_METHOD_5POINT)).per_source[SOURCE_MEASUREMENTS]
        assert sr.dist_error not in amp_engine._NO_LOAD_HAS_FIGURES
        assert sr.sweep_ra == []

    def test_there_too_it_says_what_it_left_out(self, monkeypatch) -> None:
        params = _base(ub=FEW_UB, ra=FEW_RA, ug1_bias=FEW_BIAS, half_swing=FEW_SWING,
                       hd_method=HD_METHOD_5POINT)
        # (the lighter loads, whose lines the hot curves end before)
        held = [reason for reason in _engine().load_sweep(params, **_tab_range(params)).left_out
                if reason == SWEEP_SWING_HELD]
        assert len(held) > 30
        real = amp_engine.sweep_ra

        def sweep(*args: Any, **kwargs: Any) -> List[Dict]:
            kwargs["left_out"].extend([SWEEP_SWING_HELD] * 2)
            return real(*args, **kwargs)

        monkeypatch.setattr(amp_engine, "sweep_ra", sweep)
        sr = _engine().analyze(params).per_source[SOURCE_MEASUREMENTS]
        assert sr.dist_error == DIST_ERR_ANODE_BEYOND_SCAN
        assert [warning for warning in sr.warnings
                if warning["code"] == WARN_SWEEP_SWING_HELD] == [
                    {"code": WARN_SWEEP_SWING_HELD, "n": len(held) + 2}]

    @pytest.mark.parametrize("swing", [SWING, 0.0])
    def test_a_stage_without_a_rest_point_has_no_rows(
            self, monkeypatch, swing: float) -> None:
        """The rest point of a transformer stage does not move with the
        load: without one no load has figures, a swing set or not."""
        monkeypatch.setattr(amp_engine, "rest_on_curves",
                            lambda *args, **kwargs: None)
        params = _base(circuit=CIRCUIT_SE_XFMR, half_swing=swing)
        engine = _engine()
        sweep = engine.load_sweep(params, ra_min=SWEPT_FROM,
                                  ra_max=SWEPT_TO, steps=SWEPT_STEPS)
        assert sweep.rows == [] and sweep.method is None
        assert sweep.dist_error == DIST_ERR_NO_REST_POINT
        # nor has the load plot of the panel
        assert engine.analyze(params).per_source[
            SOURCE_MEASUREMENTS].sweep_ra == []

    def test_a_stage_the_curves_cannot_carry_has_no_rows(
            self, monkeypatch) -> None:
        """Curves that cannot carry the stage (its windings act through a
        model) carry it at no load: a swing set does not sweep them."""
        monkeypatch.setattr(AmplifierEngine, "_curves_lack_the_stage",
                            lambda self, params, model: True)
        engine = _engine()
        sweep = engine.load_sweep(
            _base(), ra_min=SWEPT_FROM, ra_max=SWEPT_TO, steps=SWEPT_STEPS)
        assert sweep.rows == [] and sweep.method is None
        assert sweep.dist_error == DIST_ERR_STAGE_NEEDS_MODEL
        # nor has the load plot of the panel
        assert engine.analyze(_base()).per_source[
            SOURCE_MEASUREMENTS].sweep_ra == []


class TestTheSweptLoads:
    """The loads a sweep must hold are swept wherever they lie: a pick
    among them does not move off a load no swept load beats. Which loads
    those are is the caller's to decide (the absolute limits of a range do
    not drop the load of a voltage stage; its factors set away do)."""

    def test_between_two_nodes_it_is_added_in_order(self) -> None:
        nodes = swept_loads(SWEPT_FROM, SWEPT_TO, SWEPT_STEPS)
        assert BETWEEN_NODES not in nodes
        assert swept_loads(SWEPT_FROM, SWEPT_TO, SWEPT_STEPS,
                           (BETWEEN_NODES,)) == sorted(nodes + [BETWEEN_NODES])

    @pytest.mark.parametrize("outside", [SWEPT_FROM - 1.0, SWEPT_TO + 1.0])
    def test_outside_the_range_it_is_added_too(self, outside: float) -> None:
        """Past the absolute limits of a range: the load of a voltage
        stage above them was not swept, and a press moved off it to a
        worse one."""
        nodes = swept_loads(SWEPT_FROM, SWEPT_TO, SWEPT_STEPS)
        assert swept_loads(SWEPT_FROM, SWEPT_TO, SWEPT_STEPS,
                           (outside,)) == sorted(nodes + [outside])

    def test_on_a_node_it_is_not_added_twice(self) -> None:
        nodes = swept_loads(SWEPT_FROM, SWEPT_TO, SWEPT_STEPS)
        for at in (nodes[4], math.nextafter(nodes[4], SWEPT_TO)):
            assert swept_loads(SWEPT_FROM, SWEPT_TO, SWEPT_STEPS,
                               (at,)) == nodes

    def test_every_load_asked_for_once(self) -> None:
        nodes = swept_loads(SWEPT_FROM, SWEPT_TO, SWEPT_STEPS)
        asked = (SWEPT_TO + 1.0, BETWEEN_NODES, SWEPT_FROM - 1.0,
                 BETWEEN_NODES, nodes[4])
        assert swept_loads(SWEPT_FROM, SWEPT_TO, SWEPT_STEPS, asked) == sorted(
            nodes + [SWEPT_FROM - 1.0, BETWEEN_NODES, SWEPT_TO + 1.0])

    def test_without_it_the_nodes_are_those_of_the_range(self) -> None:
        span = SWEPT_TO - SWEPT_FROM
        assert swept_loads(SWEPT_FROM, SWEPT_TO, SWEPT_STEPS) == [
            SWEPT_FROM + span * i / (SWEPT_STEPS - 1)
            for i in range(SWEPT_STEPS)]

    def test_each_stands_where_the_field_of_a_load_can(self) -> None:
        panel = AmpControlPanel()
        assert {field.decimals() for field in (
            panel.ra_spin, panel.pp_raa_spin, panel.cf_rl_spin)} == {LOAD_DECIMALS}
        loads = swept_loads(0.6123, 23.4567, 100)
        assert len(loads) == 100 and 0.6123 <= loads[0] and loads[-1] <= 23.4567
        assert loads == [round(load, LOAD_DECIMALS) for load in loads]

    @pytest.mark.parametrize("low, high, loads", [
        (RA_PANEL, RA_PANEL, [RA_PANEL]),
        (10.0, 10.02, [10.0, 10.01, 10.02]),
        # (between two steps of the field: the end of the range)
        (10.003, 10.007, [10.003])])
    def test_each_is_swept_once(self, low: float, high: float,
                                loads: List[float]) -> None:
        assert swept_loads(low, high, 100) == loads

    def test_the_sweep_reads_it(self) -> None:
        rows = sweep_ra(_points(), UB, SWEPT_FROM, SWEPT_TO, ug1_bias=BIAS,
                        half_swing=SWING, steps=SWEPT_STEPS,
                        include=(BETWEEN_NODES,))
        assert BETWEEN_NODES in [row["ra"] for row in rows]


class TestOptimizeRa:
    """The button takes the engine's load sweep over its own loads, the
    load of the panel among them, and says why when no load has
    figures."""

    def test_it_asks_for_the_load_plot_over_its_loads(
            self, monkeypatch) -> None:
        seen: Dict[str, Any] = {}

        def sweep(points: List[Dict], ub: float, **kwargs: Any) -> List[Dict]:
            seen.update(kwargs)
            return _rows((2.0, 1.0, 1.5))

        params = _base()
        host = _host(monkeypatch, params, sweep=sweep)
        host.optimize_ra()
        cfg = host._config
        assert seen["ra_min"] == max(cfg.amp_opt_ra_min_abs_kohm,
                                     RA_PANEL * cfg.amp_opt_ra_min_factor)
        assert seen["ra_max"] == min(cfg.amp_opt_ra_max_abs_kohm,
                                     RA_PANEL * cfg.amp_opt_ra_max_factor)
        assert seen["steps"] == cfg.amp_opt_ra_steps
        # every load of the plot of the tab its factors take in, the load
        # of the panel among them
        assert list(seen["include"]) == _plot_loads_taken(params, cfg)
        assert RA_PANEL in seen["include"]
        # the method and the swing of the figures of the panel
        assert seen["hd_method"] == resolve_hd_method(
            params.hd_method, SOURCE_MEASUREMENTS) == HD_METHOD_CHEBYSHEV
        assert seen["half_swing"] == SWING
        host.panel.ra_spin.setValue.assert_called_once_with(6.0)
        assert host.status_label.text() == ""

    def test_on_auto_it_holds_the_swing_of_the_panel(
            self, monkeypatch, el84) -> None:
        """EL84 on its model at the edge of the measured levels, DFT: the
        panel reads ±3 V; the button sets a load from rows at that swing
        — read anew at its load by 5-point, it had no swing and
        refused."""
        params = _el84_stage(_top_level(el84), HD_METHOD_DFT)
        engine = _el84_engine(el84)
        swings: List[float] = []
        real = amp_engine.sweep_ra

        def spy(*args: Any, **kwargs: Any) -> List[Dict]:
            rows = real(*args, **kwargs)
            swings.extend(row["half_swing"] for row in rows)
            return rows

        host = _host(monkeypatch, params, engine=engine, sweep=spy,
                     ug2_filter=SCREEN_LEVEL)
        said = _said(monkeypatch)
        host.optimize_ra()
        panel = engine.analyze(dataclasses.replace(
            params, ug2_filter=SCREEN_LEVEL)).per_source[
                MODEL_TYPE_KOREN].dist
        assert said == {}
        assert swings and set(swings) == {panel["half_swing"]}
        host.panel.ra_spin.setValue.assert_called_once()

    def test_a_second_press_keeps_the_load_it_found(
            self, monkeypatch, el84) -> None:
        engine = _el84_engine(el84)
        params = AmpParams(**CREEP)
        host = _host(monkeypatch, params, engine=engine,
                     ug2_filter=SCREEN_LEVEL)
        # the loads of the button as shipped
        host._config = AppConfig()
        cfg = host._config
        host.optimize_ra()
        (found,), _ = host.panel.set_stage_load.call_args
        host.panel.params_snapshot.return_value = (
            dataclasses.replace(params, ra=found))
        host.optimize_ra()
        (again,), _ = host.panel.set_stage_load.call_args
        assert again == found
        # the scene: on the loads of the second press without the load
        # found, the least THD is worse than at that load
        stage = dataclasses.replace(params, ra=found, ug2_filter=SCREEN_LEVEL)
        bare = engine.load_sweep(
            stage, ra_min=max(cfg.amp_opt_ra_min_abs_kohm,
                              found * cfg.amp_opt_ra_min_factor),
            ra_max=min(cfg.amp_opt_ra_max_abs_kohm,
                       found * cfg.amp_opt_ra_max_factor),
            steps=cfg.amp_opt_ra_steps).rows
        kept = engine.load_sweep(stage, ra_min=found, ra_max=found,
                                 steps=1).rows
        assert min(row["thd"] for row in bare) > kept[0]["thd"]

    def test_a_range_set_away_from_the_panel_reads_only_its_loads(
            self, monkeypatch) -> None:
        """The loads of the button end below the load of the panel, which
        holds the swing of the scene while none of them does: every load
        is left out, and the button says so — it does not keep the load
        of the panel it was set to look away from."""
        host = _host(monkeypatch, _base(ra=HOLDING_RA))
        host._config = dataclasses.replace(
            host._config, amp_opt_ra_max_factor=AWAY_MAX_FACTOR)
        said = _said(monkeypatch)
        host.optimize_ra()
        assert said == _refused(t("msg.Ra_sweep_left_out",
                                  reasons=t("amp.left_out_swing_held")))
        host.panel.ra_spin.setValue.assert_not_called()
        # the scene: the load of the panel holds the swing
        assert _engine().load_sweep(_base(ra=HOLDING_RA), ra_min=HOLDING_RA,
                                    ra_max=HOLDING_RA, steps=1).rows

    def test_the_absolute_limits_do_not_drop_the_load_of_the_panel(
            self, monkeypatch) -> None:
        """A voltage stage above the upper absolute limit of the button
        (ECC82 at 220 kΩ, 200 kΩ shipped): its load is swept, and a press
        does not move off it when no swept load beats it — the limit
        dropped it, and a press went from 1.69 % to 1.82 %."""
        host = _host(monkeypatch, _base(), sweep=_least_at(RA_PANEL))
        host._config = dataclasses.replace(
            host._config,
            amp_opt_ra_max_abs_kohm=RA_PANEL * AWAY_MAX_FACTOR)
        host.optimize_ra()
        host.panel.ra_spin.setValue.assert_called_once_with(
            RA_PANEL)

    def test_it_does_not_fall_behind_the_mark_of_the_plot(
            self, monkeypatch) -> None:
        """The least THD at a load of the plot of the tab that the even
        loads of the button step over: the press sets it — the load the
        mark of the plot stands at (the coarser grid of the button set
        2.84 kΩ, 20.19 %, beside the mark at 4.0, 18.71 %)."""
        params = _base()
        host = _host(monkeypatch, params)
        cfg = host._config
        grid = swept_loads(
            max(cfg.amp_opt_ra_min_abs_kohm,
                RA_PANEL * cfg.amp_opt_ra_min_factor),
            min(cfg.amp_opt_ra_max_abs_kohm,
                RA_PANEL * cfg.amp_opt_ra_max_factor), cfg.amp_opt_ra_steps)
        mark = max(_plot_loads_taken(params, cfg),
                   key=lambda load: min(abs(load - node) for node in grid))
        # the scene: a load of the plot no node of the button stands at
        assert mark != RA_PANEL and mark not in grid
        monkeypatch.setattr(amp_engine, "sweep_ra", _least_at(mark))
        host.optimize_ra()
        host.panel.ra_spin.setValue.assert_called_once_with(mark)

    @pytest.mark.parametrize("factors, inside", [
        # set away below, or above, the load of the panel
        (dict(amp_opt_ra_max_factor=AWAY_MAX_FACTOR), False),
        (dict(amp_opt_ra_min_factor=1.0 / AWAY_MAX_FACTOR), False),
        # ending at the load of the panel: it is inside
        (dict(amp_opt_ra_max_factor=1.0), True),
        (dict(amp_opt_ra_min_factor=1.0), True)])
    def test_its_factors_bound_the_loads_of_the_plot_it_takes(
            self, monkeypatch, factors: Dict[str, float],
            inside: bool) -> None:
        seen: Dict[str, Any] = {}

        def sweep(points: List[Dict], ub: float, **kwargs: Any) -> List[Dict]:
            seen.update(kwargs)
            return _rows((1.0,))

        params = _base()
        host = _host(monkeypatch, params, sweep=sweep)
        host._config = dataclasses.replace(host._config, **factors)
        host.optimize_ra()
        cfg = host._config
        low = RA_PANEL * cfg.amp_opt_ra_min_factor
        high = RA_PANEL * cfg.amp_opt_ra_max_factor
        assert seen["include"]
        assert all(low <= load <= high for load in seen["include"])
        assert (RA_PANEL in seen["include"]) is inside
        assert list(seen["include"]) == _plot_loads_taken(params, cfg)

    @pytest.mark.parametrize("config", [
        # the factors above the upper limit: 2·Ra = 20 kΩ over 15 ...
        dict(amp_opt_ra_min_factor=2.0, amp_opt_ra_max_abs_kohm=15.0),
        # ... and below the lower one: 0.5·Ra = 5 kΩ under 6
        dict(amp_opt_ra_max_factor=0.5, amp_opt_ra_min_abs_kohm=6.0)])
    def test_factors_and_limits_that_do_not_overlap_leave_no_load(
            self, monkeypatch, config: Dict[str, float]) -> None:
        """Swept from one end to the other, the empty range set a load
        both exclude (ECC82 at 220 kΩ with the factor 2: 270.3 kΩ)."""
        swept: List[Dict] = []

        def sweep(points: List[Dict], ub: float, **kwargs: Any) -> List[Dict]:
            swept.append(kwargs)
            return _rows((1.0,))

        host = _host(monkeypatch, _base(), sweep=sweep)
        host._config = dataclasses.replace(host._config, **config)
        said = _said(monkeypatch)
        host.optimize_ra()
        cfg = host._config
        assert said == {"title": t("amp.opt_ra"), "text": t(
            "msg.Ra_range_empty",
            low=as_set(RA_PANEL * cfg.amp_opt_ra_min_factor),
            high=as_set(RA_PANEL * cfg.amp_opt_ra_max_factor),
            min=as_set(cfg.amp_opt_ra_min_abs_kohm),
            max=as_set(cfg.amp_opt_ra_max_abs_kohm))}
        assert swept == []
        host.panel.ra_spin.setValue.assert_not_called()

    @pytest.mark.parametrize("one, other", [
        ("amp_opt_ra_min_factor", "amp_opt_ra_max_factor"),
        ("amp_opt_ra_min_abs_kohm", "amp_opt_ra_max_abs_kohm")])
    def test_the_two_ends_of_a_range_stand_in_either_order(
            self, monkeypatch, one: str, other: str) -> None:
        """2 and 0.8 of 10 kOhm: "20–8 kOhm" overlapped with no limit, and the
        button refused."""
        swept = calls_of(monkeypatch, amp_engine, "sweep_ra")
        said, tips = _said(monkeypatch), set()
        config = dataclasses.replace(AppConfig(), amp_opt_ra_steps=QUICK_STEPS,
                                     amp_opt_ra_min_factor=AWAY_MAX_FACTOR,
                                     amp_opt_ra_max_factor=2.0)
        turned = dataclasses.replace(config, **{
            one: getattr(config, other), other: getattr(config, one)})
        for told in (config, turned):
            host = _host(monkeypatch, _base())
            host._config = told
            host.optimize_ra()
            panel = AmpControlPanel(app_config=told)
            tips.add(panel.opt_ra_btn.toolTip())
        assert said == {} and len(tips) == 1
        assert [(call["ra_min"], call["ra_max"]) for call in swept] == [
            (RA_PANEL * AWAY_MAX_FACTOR, RA_PANEL * 2.0)] * 2

    @pytest.mark.parametrize("one, other", [("ra_min_factor", "ra_max_factor"), ("ra_min_abs", "ra_max_abs")])
    def test_so_do_those_of_the_load_plot(self, one: str, other: str) -> None:
        told = AmpParams(circuit=CIRCUIT_SE, ra=RA_PANEL, ra_steps=QUICK_STEPS)
        turned = dataclasses.replace(told, **{one: getattr(told, other), other: getattr(told, one)})
        loads = AmplifierEngine().load_plot_loads(told)
        assert loads[0] < RA_PANEL < loads[-1]
        assert AmplifierEngine().load_plot_loads(turned) == loads

    def test_the_field_holds_the_load_it_found(self, window, monkeypatch) -> None:
        """... and the panel the figure it was chosen by: 14.2034 kOhm stood in
        the field as 14.20, at another distortion than the mark of the plot."""
        panel, plots = window.amp_control_panel, window.plot_mgr
        for field, value in ((panel.ub_spin, UB), (panel.ra_spin, UNEVEN_RA),
                             (panel.ug1_spin, BIAS), (panel.swing_spin, SWING)):
            field.setValue(value)
        plots.points = _points()
        plots.invalidate_cache()
        plots.render_all()
        sweep, found = AmplifierEngine.load_sweep, []

        def watched(engine: AmplifierEngine, *args: Any, **asked: Any) -> Any:
            found.append(sweep(engine, *args, **asked))
            return found[-1]

        monkeypatch.setattr(AmplifierEngine, "load_sweep", watched)
        panel.opt_ra_btn.click()
        best = min(found[0].rows, key=lambda row: row["thd"])
        assert best["ra"] != UNEVEN_RA and panel.ra_spin.value() == best["ra"]
        dist = window.amplifier.result.per_source[SOURCE_MEASUREMENTS].dist
        assert dist["thd"] == pytest.approx(best["thd"], rel=1e-9)

    def test_a_range_of_one_load_is_swept(self, monkeypatch) -> None:
        """The boundary: the factors end where the limit does — one load,
        not an empty range."""
        swept: List[Dict] = []

        def sweep(points: List[Dict], ub: float, **kwargs: Any) -> List[Dict]:
            swept.append(kwargs)
            return _rows((1.0,))

        host = _host(monkeypatch, _base(), sweep=sweep)
        host._config = dataclasses.replace(
            host._config, amp_opt_ra_min_factor=1.0,
            amp_opt_ra_max_abs_kohm=RA_PANEL)
        said = _said(monkeypatch)
        host.optimize_ra()
        assert said == {}
        assert swept and swept[0]["ra_min"] == swept[0]["ra_max"] == RA_PANEL

    def test_the_least_thd_at_the_end_is_said(self, monkeypatch) -> None:
        host = _host(monkeypatch, _base(),
                     sweep=lambda points, ub, **kwargs: _rows((2.0, 1.5, 1.0)))
        host.optimize_ra()
        host.panel.ra_spin.setValue.assert_called_once_with(8.0)
        assert host.status_label.text() == t("amp.opt_ra_at_edge", ra="8.0")

    def test_every_load_left_out_says_why(self, monkeypatch) -> None:
        def sweep(points: List[Dict], ub: float, **kwargs: Any) -> List[Dict]:
            kwargs["left_out"].extend([SWEEP_SWING_HELD] * len(swept_loads(
                kwargs["ra_min"], kwargs["ra_max"], kwargs["steps"], kwargs["include"])))
            return []

        host = _host(monkeypatch, _base(), sweep=sweep)
        said = _said(monkeypatch)
        host.optimize_ra()
        assert said == _refused(t("msg.Ra_sweep_left_out",
                                  reasons=t("amp.left_out_swing_held")))
        host.panel.ra_spin.setValue.assert_not_called()

    def test_it_sweeps_at_the_screen_level_of_the_window(
            self, monkeypatch) -> None:
        seen: Dict[str, Any] = {}

        def sweep(points: List[Dict], ub: float, **kwargs: Any) -> List[Dict]:
            seen.update(kwargs)
            return _rows((1.0,))

        host = _host(monkeypatch, _base(), sweep=sweep,
                     engine=_engine_with_screens(), ug2_filter=SCREEN_LEVEL)
        host.optimize_ra()
        assert seen["ug2_filter"] == SCREEN_LEVEL
        # the snapshot of the panel stays as it was
        assert host.panel.params_snapshot().ug2_filter is None

    def test_without_figures_at_its_load_it_says_the_reason_of_the_panel(
            self, monkeypatch) -> None:
        params = _base(ra=RA_NONE, half_swing=0.0,
                       hd_method=HD_METHOD_5POINT)
        host = _host(monkeypatch, params)
        said = _said(monkeypatch)
        host.optimize_ra()
        sr = _engine().analyze(params).per_source[SOURCE_MEASUREMENTS]
        # the scene: no figures, and a reason that names some
        assert sr.dist is None and sr.dist_error_params
        assert said == _refused(
            dist_error_html(sr.dist_error, sr.dist_error_params))
        host.panel.ra_spin.setValue.assert_not_called()

    def test_a_method_that_reads_no_load_is_said(self, monkeypatch) -> None:
        """Chebyshev at a swing of three levels reads no load — the panel
        reads its own load by 5-point instead — and the button says that,
        not the reason of a stage without figures; nor that of the two lightest
        loads alone, where the curves do not hold the swing."""
        params = _base(half_swing=FEW_LEVELS_SWING,
                       hd_method=HD_METHOD_CHEBYSHEV)
        sr = _engine().analyze(params).per_source[SOURCE_MEASUREMENTS]
        assert sr.dist is not None and sr.method_used == HD_METHOD_5POINT
        host = _host(monkeypatch, params)
        said = _said(monkeypatch)
        host.optimize_ra()
        assert said == _refused(t("msg.Ra_sweep_method_reads_none",
                                  method=method_label(HD_METHOD_CHEBYSHEV)))

    def test_a_source_asking_for_the_screen_voltage_is_said(
            self, monkeypatch, el84) -> None:
        params = _el84_stage(_middle_level(el84), HD_METHOD_DFT)
        host = _host(monkeypatch, params,
                     engine=_el84_engine(el84, with_screen=False))
        said = _said(monkeypatch)
        host.optimize_ra()
        assert said == _refused(t("amp.Needs_Ug2_cancelled"))


class TestTheMarksOfTheLoadPlot:
    """The marks of the least THD and the most power stand on the curve
    of the source the tools compute with — the curve "Optimize Ra" picks
    its load from; on the first curve the mark and the button disagreed.
    A note stands where the axes leave it room: along the load axis as
    far as its point stands along it (the axis holds every curve and the
    line of the load of the panel), above a point in the lower half of
    the left axis and below one in the upper half; the two notes of one
    point one over the other."""

    @staticmethod
    def _curve(loads: List[float], thds: List[float],
               pouts: Optional[List[float]] = None,
               **extra: float) -> List[Dict]:
        """Rows of a load sweep; the power grows with the load unless
        ``pouts`` says otherwise; ``extra`` — a figure of every row."""
        pouts = pouts or [100.0 + ra for ra in loads]
        return [dict({"ra": ra, "thd": thd, "hd2": thd, "hd3": 0.1,
                      "pout_mw": pout}, **extra)
                for ra, thd, pout in zip(loads, thds, pouts)]

    @staticmethod
    def _notes(curves: Dict[str, List[Dict]], tools_source: Optional[str],
               params: Optional[AmpParams] = None,
               circuit: str = CIRCUIT_SE) -> Dict[str, Tuple[float, float]]:
        """The notes of the load plot drawn of ``curves``, each with where
        it is tied to its point: across its width and its height."""
        tab = AmplifierTab()
        try:
            show_the_sweep(tab.hd_ra_plot, AnalysisResult(
                circuit=circuit, params=params or _base(),
                per_source={name: SourceResult(sweep_ra=rows)
                            for name, rows in curves.items()},
                tools_source=tools_source))
            return {item.textItem.toPlainText(): (item.anchor.x(),
                                                  item.anchor.y())
                    for item in tab.hd_ra_plot.getPlotItem().items
                    if isinstance(item, pg.TextItem)}
        finally:
            tab.deleteLater()

    @staticmethod
    def _least(notes: Dict[str, Tuple[float, float]]) -> str:
        return next(text for text in notes if text.startswith("min THD"))

    @staticmethod
    def _most(notes: Dict[str, Tuple[float, float]]) -> str:
        return next(text for text in notes if text.startswith("max Pout"))

    def test_the_marks_stand_on_the_curve_of_the_tools(self) -> None:
        notes = self._notes({
            SOURCE_MEASUREMENTS: self._curve([2.0, 4.0, 6.0], [3.0, 1.0, 2.0]),
            MODEL_TYPE_KOREN: self._curve([2.0, 4.0, 6.0], [2.5, 2.0, 1.5])},
            MODEL_TYPE_KOREN)
        least = self._least(notes)
        assert "1.50%" in least
        assert source_label(MODEL_TYPE_KOREN) in least

    def test_without_rows_there_the_first_curve_with_rows(self) -> None:
        notes = self._notes({
            SOURCE_MEASUREMENTS: self._curve([2.0, 4.0, 6.0], [3.0, 1.0, 2.0]),
            MODEL_TYPE_KOREN: []}, MODEL_TYPE_KOREN)
        least = self._least(notes)
        assert "1.00%" in least
        assert source_label(SOURCE_MEASUREMENTS) in least

    @pytest.mark.parametrize("thds, pouts, on_the_left", [
        # the most power at the least load, where the distortion is high (the
        # least of it, on the right, is no low mark either)
        ([6.0, 5.0, 4.0], [130.0, 120.0, 110.0], False),
        ([6.0, 5.0, 4.0], [110.0, 120.0, 130.0], True),
        # a mark in both corners: the higher one has it
        ([4.0, 5.0, 6.0], [110.0, 120.0, 130.0], True)])
    def test_the_legend_leaves_the_corner_a_mark_stands_in(
            self, thds: List[float], pouts: List[float], on_the_left: bool) -> None:
        tab = AmplifierTab()
        for rows in (pouts, pouts[::-1], pouts):       # (and comes back to it)
            show_the_sweep(tab.hd_ra_plot, AnalysisResult(
                circuit=CIRCUIT_SE, params=_base(ra=4.0),
                per_source={SOURCE_MEASUREMENTS: SourceResult(
                    sweep_ra=self._curve([2.0, 4.0, 6.0], thds, rows))}))
        # (an offset below zero is counted from the right edge)
        legend = tab.hd_ra_plot.getPlotItem().legend
        assert (legend.opts["offset"][0] > 0) is on_the_left

    def test_the_side_of_a_note_goes_by_every_curve_drawn(self) -> None:
        """The least THD stands in the right half of its own curve and in
        the left half of the plot: its note stands as far right of it as
        the point stands left on the plot."""
        inside = _base(ra=3.0)
        notes = self._notes({
            SOURCE_MEASUREMENTS: self._curve([1.0, 2.0, 3.0, 4.0, 5.0],
                                             [5.0, 4.0, 3.0, 2.0, 2.5]),
            MODEL_TYPE_KOREN: self._curve([1.0, 25.0, 50.0],
                                          [6.0, 5.0, 4.0])},
            SOURCE_MEASUREMENTS, params=inside)
        across, _up = notes[self._least(notes)]
        assert across == pytest.approx((4.0 - 1.0) / (50.0 - 1.0))
        # alone, its curve is the plot
        alone = self._notes({SOURCE_MEASUREMENTS: self._curve(
            [1.0, 2.0, 3.0, 4.0, 5.0], [5.0, 4.0, 3.0, 2.0, 2.5])},
            SOURCE_MEASUREMENTS, params=inside)
        across, _up = alone[self._least(alone)]
        assert across == pytest.approx((4.0 - 1.0) / (5.0 - 1.0))

    def test_the_axis_holds_the_load_of_the_panel(self) -> None:
        """The lightest loads left out, the line of the load of the panel
        stands far left of the rows: the axis holds it, and so does the
        place of a note (by the rows alone, the note of a point right of
        their middle ran off the left edge)."""
        rows = {SOURCE_MEASUREMENTS: self._curve(
            [17.0, 19.0, 21.0, 23.0, 25.0], [5.0, 4.0, 3.0, 2.0, 2.5])}
        notes = self._notes(rows, SOURCE_MEASUREMENTS, params=_base(ra=4.0))
        across, _up = notes[self._least(notes)]
        assert across == pytest.approx((23.0 - 4.0) / (25.0 - 4.0))

    @pytest.mark.parametrize("circuit", [CIRCUIT_CF, CIRCUIT_PP])
    def test_a_stage_without_the_line_goes_by_its_rows(
            self, circuit: str) -> None:
        """A pair and a follower draw no line of a load: the axis holds
        the rows alone."""
        rows = {SOURCE_MEASUREMENTS: self._curve(
            [17.0, 19.0, 21.0, 23.0, 25.0], [5.0, 4.0, 3.0, 2.0, 2.5])}
        notes = self._notes(rows, SOURCE_MEASUREMENTS, params=_base(ra=4.0),
                            circuit=circuit)
        across, _up = notes[self._least(notes)]
        assert across == pytest.approx((23.0 - 17.0) / (25.0 - 17.0))

    @pytest.mark.parametrize("thds, across", [
        ([1.0, 2.0, 3.0], _NOTE_RIGHT_OF_POINT),
        ([3.0, 2.0, 1.0], _NOTE_LEFT_OF_POINT)])
    def test_at_an_end_of_the_axis_the_note_stands_inward(
            self, thds: List[float], across: float) -> None:
        notes = self._notes({SOURCE_MEASUREMENTS: self._curve(
            [2.0, 4.0, 6.0], thds)}, SOURCE_MEASUREMENTS,
            params=_base(ra=4.0))
        assert notes[self._least(notes)][0] == across

    def test_one_load_centres_its_note(self) -> None:
        notes = self._notes({SOURCE_MEASUREMENTS: self._curve([5.0], [2.0])},
                            SOURCE_MEASUREMENTS, params=_base(ra=5.0))
        assert notes[self._least(notes)][0] == pytest.approx(
            (_NOTE_RIGHT_OF_POINT + _NOTE_LEFT_OF_POINT) / 2.0)

    @pytest.mark.parametrize("thds, pouts, least_up, most_up", [
        # the least THD low on the left axis, the most power high on it
        ([1.0, 8.0, 9.0], [100.0, 300.0, 200.0],
         _NOTE_ABOVE_POINT, _NOTE_BELOW_POINT),
        # every THD high: the least too; the most power low
        ([8.0, 9.0, 10.0], [100.0, 200.0, 300.0],
         _NOTE_BELOW_POINT, _NOTE_BELOW_POINT),
        ([2.0, 1.0, 9.0], [300.0, 100.0, 200.0],
         _NOTE_ABOVE_POINT, _NOTE_ABOVE_POINT)])
    def test_a_note_stands_toward_the_room_its_level_leaves(
            self, thds: List[float], pouts: List[float], least_up: int,
            most_up: int) -> None:
        """Above a point in the lower half of the left axis, below one in
        the upper half: always above, the note of the least THD ran off
        the top; always below, that of the most power off the bottom."""
        notes = self._notes({SOURCE_MEASUREMENTS: self._curve(
            [2.0, 4.0, 6.0], thds, pouts)}, SOURCE_MEASUREMENTS,
            params=_base(ra=4.0))
        assert notes[self._least(notes)][1] == least_up
        assert notes[self._most(notes)][1] == most_up

    def test_a_point_at_the_middle_of_the_left_axis_has_its_note_below(
            self) -> None:
        """The boundary: above only a point strictly in the lower half (the
        axis runs from the HD3 of 0.1 % to the THD of 10 %)."""
        notes = self._notes({SOURCE_MEASUREMENTS: self._curve(
            [2.0, 4.0], [(0.1 + 10.0) / 2.0, 10.0])}, SOURCE_MEASUREMENTS,
            params=_base(ra=4.0))
        assert notes[self._least(notes)][1] == _NOTE_BELOW_POINT

    @pytest.mark.parametrize("thds, least_up, most_up", [
        ([3.0, 2.0, 1.0], _NOTE_ABOVE_POINT, _NOTE_ABOVE_POINT + 1),
        ([9.0, 9.5, 8.0], _NOTE_BELOW_POINT, _NOTE_BELOW_POINT - 1)])
    def test_the_two_notes_of_one_point_stand_one_over_the_other(
            self, thds: List[float], least_up: int, most_up: int) -> None:
        notes = self._notes({SOURCE_MEASUREMENTS: self._curve(
            [2.0, 4.0, 6.0], thds)}, SOURCE_MEASUREMENTS,
            params=_base(ra=4.0))
        least, most = notes[self._least(notes)], notes[self._most(notes)]
        assert least[1] == least_up and most[1] == most_up
        assert least[0] == most[0]

    @pytest.mark.parametrize("shown, figure, value", [
        ("show_gzp", "gain", 100.0),
        ("show_gzp", "zout", 100.0),
        ("show_gzp", "pa_mw", 100.0 * MW_PER_W),
        ("show_hd45", "hd4", 100.0),
        ("show_hd45", "hd5", 100.0)])
    def test_the_left_axis_holds_what_is_drawn_on_it(
            self, shown: str, figure: str, value: float) -> None:
        """A figure drawn on the left axis far above the THD: the least
        THD stands in the lower half of the axis, its note above it — by
        the THD alone it stood in the upper half. No line of Pa max: it
        would stretch the axis by itself."""
        rows = {SOURCE_MEASUREMENTS: self._curve(
            [2.0, 4.0, 6.0], [5.0, 6.0, 7.0], **{figure: value})}
        drawn = self._notes(rows, SOURCE_MEASUREMENTS, params=_base(
            ra=4.0, pa_max=0.0, **{shown: True}))
        assert drawn[self._least(drawn)][1] == _NOTE_ABOVE_POINT
        hidden = self._notes(rows, SOURCE_MEASUREMENTS,
                             params=_base(ra=4.0, pa_max=0.0))
        assert hidden[self._least(hidden)][1] == _NOTE_BELOW_POINT

    def test_the_left_axis_holds_the_line_of_pa_max(self) -> None:
        rows = {SOURCE_MEASUREMENTS: self._curve(
            [2.0, 4.0, 6.0], [5.0, 6.0, 7.0], pa_mw=1.0)}
        notes = self._notes(rows, SOURCE_MEASUREMENTS, params=_base(
            ra=4.0, show_gzp=True, pa_max=100.0))
        assert notes[self._least(notes)][1] == _NOTE_ABOVE_POINT
        bare = self._notes(rows, SOURCE_MEASUREMENTS, params=_base(
            ra=4.0, show_gzp=True, pa_max=0.0))
        assert bare[self._least(bare)][1] == _NOTE_BELOW_POINT

    @pytest.mark.parametrize("sources, tools", [
        ([SOURCE_MEASUREMENTS], SOURCE_MEASUREMENTS),
        ([SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN], MODEL_TYPE_KOREN),
        ([MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS], MODEL_TYPE_KOREN)])
    def test_the_engine_names_the_source_of_the_tools(
            self, el84, sources: List[str], tools: str) -> None:
        params = dataclasses.replace(
            _el84_stage(_middle_level(el84), HD_METHOD_5POINT),
            sources=sources, ug2_filter=SCREEN_LEVEL)
        assert _el84_engine(el84).analyze(params).tools_source == tools


class TestTheScreenVoltageGivenStays:
    """A series whose points read no screen voltage: the voltage the user
    gives the analysis stays the stage's while the data on the plots
    stay — the analysis, "Optimize Ra" and the live line take the stage
    by one recipe. Given to the panel alone, the button said the analysis
    was cancelled and the panel asked again at every update."""

    @staticmethod
    def _given(monkeypatch: pytest.MonkeyPatch,
               el84: Tuple[object, List[Dict]]) -> AmplifierController:
        points = _el84_points(el84, with_screen=False)
        engine = AmplifierEngine()
        engine.set_data(points, series_labels={}, srk=None, is_triode=False,
                        series_models={1: el84[0]},
                        series_model_parents={1: 0})
        host = _host(monkeypatch, _el84_stage(_middle_level(el84),
                                              HD_METHOD_DFT), engine=engine)
        host.stage.plots.points = points
        host.tab.render.return_value = ""
        host.tab.collect_warnings.return_value = []
        monkeypatch.setattr("app.amplifier_controller.ask_number",
                            lambda *args, **kwargs: (GIVEN_UG2, True))
        stage = dataclasses.replace(host.stage.as_analysed())
        result = engine.analyze(stage)
        # the scene: the analysis asks for the screen voltage
        assert result.error == amp_engine.VIEW_ERR_NEEDS_UG2
        host._ask_for_the_screen(result, stage)
        return host

    def test_the_stage_carries_it_while_the_data_stay(
            self, monkeypatch, el84) -> None:
        host = self._given(monkeypatch, el84)
        assert host.stage.as_analysed().ug2_filter == GIVEN_UG2
        # the panel's own snapshot is not where it is kept
        assert host.panel.params_snapshot().ug2_filter is None

    def test_other_data_ask_again(self, monkeypatch, el84) -> None:
        host = self._given(monkeypatch, el84)
        host.stage.plots.points = host.stage.plots.points[:-1]
        assert host.stage.as_analysed().ug2_filter is None

    def test_another_series_has_its_own(self, monkeypatch, el84) -> None:
        host = self._given(monkeypatch, el84)
        host.panel.params_snapshot.return_value = (
            dataclasses.replace(host.panel.params_snapshot(),
                                series_id=1))
        assert host.stage.as_analysed().ug2_filter is None

    def test_a_level_of_the_window_comes_first(
            self, monkeypatch, el84) -> None:
        host = self._given(monkeypatch, el84)
        monkeypatch.setattr(host.stage, "level_of_the_list",
                            lambda: SCREEN_LEVEL)
        assert host.stage.as_analysed().ug2_filter == SCREEN_LEVEL

    def test_optimize_ra_sweeps_at_it(self, monkeypatch, el84) -> None:
        host = self._given(monkeypatch, el84)
        seen: Dict[str, Any] = {}

        def sweep(points: List[Dict], ub: float, **kwargs: Any) -> List[Dict]:
            seen.update(kwargs)
            return _rows((1.0,))

        monkeypatch.setattr(amp_engine, "sweep_ra", sweep)
        said = _said(monkeypatch)
        host.optimize_ra()
        assert said == {}
        assert seen["ug2_filter"] == GIVEN_UG2


class TestTheTextOfAMethodThatReadsNoLoad:

    def test_no_space_after_a_name_in_a_script_without_spaces(self) -> None:
        """The translated name of the method, written in a script that
        sets no space between words, is followed by none (the text was
        taken from one that names the method by its code)."""
        spaced: List[str] = []
        for locale in available_locales():
            tr = translator_for(locale)
            label = tr(METHOD_LABEL_KEYS[HD_METHOD_CHEBYSHEV])
            text = tr("msg.Ra_sweep_method_reads_none", method=label)
            after = text[text.index(label) + len(label)]
            wide = unicodedata.east_asian_width(label[-1]) in WIDE_CHARACTERS
            if wide and after == " ":
                spaced.append(locale)
        assert spaced == []


class TestOneRecipeOfTheStage:
    """The analysis of the window, the button and its note take the stage
    by one recipe: the panel at the screen level of the window."""

    def test_the_analysis_runs_at_the_screen_level_of_the_window(self, monkeypatch,
                                                                 window) -> None:
        stage = window.amplifier.stage
        monkeypatch.setattr(stage, "engine", _engine_with_screens())
        asked: List[AmpParams] = []
        real = stage.engine.analyze

        def analyze(params: AmpParams) -> Any:
            asked.append(params)
            return real(params)

        monkeypatch.setattr(stage.engine, "analyze", analyze)
        monkeypatch.setattr(stage, "level_of_the_list",
                            lambda: SCREEN_LEVEL)
        window.amp_control_panel.settings_changed.emit()
        assert asked and asked[-1].ug2_filter == SCREEN_LEVEL
        # the snapshot of the panel stays as it was
        assert window.amp_control_panel.params_snapshot(
            ).ug2_filter is None


class TestTheNoteOfOptimizeRaLeaves:
    """The note of a least THD at the end of the swept loads is said of
    one stage, as the button computes it: the panel at the screen level
    of the window. It leaves at the next press and when that stage or its
    data change — not when only what the panel shows or limits by
    changes; a later message is not the note's to clear."""

    NOTE = ("amp.opt_ra_at_edge", "8.0")

    @staticmethod
    def _noted(monkeypatch: pytest.MonkeyPatch,
               ug2_filter: Optional[float] = None) -> AmplifierController:
        rows = [_rows((2.0, 1.5, 1.0)), _rows((2.0, 1.0, 1.5))]

        def sweep(points: List[Dict], ub: float, **kwargs: Any) -> List[Dict]:
            return rows.pop(0) if rows else []

        host = _host(monkeypatch, _base(), sweep=sweep, ug2_filter=ug2_filter,
                     engine=_engine_with_screens() if ug2_filter else None)
        host.optimize_ra()
        assert host.status_label.text() == t("amp.opt_ra_at_edge", ra="8.0")
        return host

    def test_the_next_press_takes_it_off(self, monkeypatch) -> None:
        host = self._noted(monkeypatch)
        host.optimize_ra()      # a least THD inside the loads
        assert host.status_label.text() == ""

    def test_what_was_said_meanwhile_stays(self, monkeypatch) -> None:
        host = self._noted(monkeypatch)
        host._status.say(LATER)
        host.optimize_ra()
        assert host.status_label.text() == LATER

    def test_the_same_stage_keeps_it(self, monkeypatch) -> None:
        host = self._noted(monkeypatch, ug2_filter=SCREEN_LEVEL)
        host._drop_the_note()
        assert host.status_label.text() == t("amp.opt_ra_at_edge", ra="8.0")

    def test_another_screen_level_takes_it_off(self, monkeypatch) -> None:
        host = self._noted(monkeypatch, ug2_filter=SCREEN_LEVEL)
        monkeypatch.setattr(host.stage, "level_of_the_list",
                            lambda: OTHER_SCREEN_LEVEL)
        host._drop_the_note()
        assert host.status_label.text() == ""

    def test_other_data_take_it_off(self, monkeypatch) -> None:
        host = self._noted(monkeypatch)
        host.stage.engine.set_data(
            [dict(point, ia=point["ia"] * 1.01) for point in _points()],
            series_labels={}, srk=None, is_triode=True, series_models=None)
        host._drop_the_note()
        assert host.status_label.text() == ""

    @pytest.mark.parametrize(
        "name", [item.name for item in dataclasses.fields(AmpParams)])
    def test_a_field_of_the_stage_takes_it_off_one_only_shown_does_not(
            self, monkeypatch, name: str) -> None:
        host = self._noted(monkeypatch)
        base = host.panel.params_snapshot()
        host.panel.params_snapshot.return_value = (
            dataclasses.replace(base, **{name: _another(getattr(base, name))}))
        host._drop_the_note()
        stays = host.status_label.text() == t("amp.opt_ra_at_edge", ra="8.0")
        assert stays is (name in SHOWN_ONLY_FIELDS)

    def test_the_fields_only_shown_are_fields(self) -> None:
        assert SHOWN_ONLY_FIELDS <= {item.name
                                     for item in dataclasses.fields(AmpParams)}

    def test_the_window_asks_at_every_update(self, window) -> None:
        """The update of the panel is where a changed stage is seen."""
        window._line.say_for_now(ABOUT_THE_LOAD, "a note of another stage")
        window.amplifier._note_is_of = ("not this stage", 0)
        window.amp_control_panel.settings_changed.emit()
        assert window.status_label.text() == t("conn.Disconnected")
        assert window.amplifier._note_is_of is None
