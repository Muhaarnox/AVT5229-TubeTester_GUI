"""A single-ended stage with windings, asked with several data sources.

A screen tap, a cathode winding or a screen resistor that moves the
screen against the cathode acts through a tube model. With the measured
curves AND a fitted model ticked — the state a fit leaves the panel in —
the stage keeps its windings for the model, the way the optimizer
computes it, and the measured curves, which cannot carry them, have no
figures and say why. Dropping the windings for both left the panel
computing another stage than the optimizer offered a point of.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Tuple

import pytest

from PySide6.QtWidgets import QApplication

from app.amp_results_text import swing_shown
from app.amplifier_report import dist_error_html
from app.amplifier_tab import AmplifierTab, source_label
from i18n_setup import t
from lm19.amp_engine import (
    WARN_COUPLING_NEEDS_MODEL,
    WARN_SCREEN_RESISTOR_NEEDS_MODEL,
    AmplifierEngine,
    AmpParams,
)
from lm19.amplifier import KEY_GRID_CATHODE
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    DIST_ERR_STAGE_NEEDS_MODEL,
    HD_METHOD_DFT,
)
from lm19.constants import MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS
from lm19.tube_sim import PENTODE_PRESETS, quick_pentode, quick_triode
from tests._plots import show_the_sweep

# the series a fit leaves its curves in: the model belongs to the scan
MODEL_SID = 7
UB = 320.0
UG2 = 250.0
BIAS = -9.0
SWING = 6.0
RA = 5.2
RA_DC = 0.07
TAP = 0.4
GAMMA = 0.1
SCREEN_RESISTOR_KOHM = 1.0
NO_PA_LIMIT_W = 1000.0
BOTH = [SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN]
# the scan goes past UB, where the transformer stage rests
SCANNED_TO_V = 400.0
SCAN_STEP_V = 10.0


@pytest.fixture(scope="module")
def el84() -> Tuple[object, List[Dict]]:
    """EL84 scanned past the supply voltage of the stage: a transformer
    stage rests near its supply, and on curves that end below it the
    signal line through that rest point leaves the scan — only a model
    goes on past a scan."""
    model, _points = quick_pentode("EL84")
    grid = dataclasses.replace(PENTODE_PRESETS["EL84"],
                               ua=(0.0, SCANNED_TO_V, SCAN_STEP_V))
    return model, model.generate_scan(grid)


def _engine(tube: Tuple[object, List[Dict]], *,
            is_triode: bool = False) -> AmplifierEngine:
    """A scan with a model fitted to it — the way the window keeps them:
    the model in a series of its own, tied to the scan."""
    model, points = tube
    curves = [dict(p, series_id=MODEL_SID) for p in points]
    engine = AmplifierEngine()
    engine.set_data(points + curves, series_labels={}, srk=None,
                    is_triode=is_triode,
                    series_models={MODEL_SID: model},
                    series_model_parents={MODEL_SID: 0})
    return engine


def _params(**overrides: object) -> AmpParams:
    fields: Dict[str, object] = dict(
        circuit=CIRCUIT_SE_XFMR, ub=UB, ug1_bias=BIAS, half_swing=SWING,
        ra=RA, ra_dc=RA_DC, ug2_filter=UG2, hd_method=HD_METHOD_DFT,
        series_id=0, sources=list(BOTH), pa_max=NO_PA_LIMIT_W,
        ul_tap=TAP, cathode_winding=GAMMA, amp_steps=6, ra_steps=3)
    fields.update(overrides)
    return AmpParams(**fields)


def _codes(result: object) -> set:
    return {w["code"] for sr in result.per_source.values()
            for w in sr.warnings}


class TestTheModelKeepsTheWindingsBesideTheCurves:

    @pytest.fixture(scope="class")
    def both(self, el84: Tuple[object, List[Dict]]) -> object:
        return _engine(el84).analyze(_params())

    @pytest.fixture(scope="class")
    def alone(self, el84: Tuple[object, List[Dict]]) -> object:
        return _engine(el84).analyze(_params(sources=[MODEL_TYPE_KOREN]))

    def test_the_load_is_that_of_the_stage_with_its_windings(
            self, both: object) -> None:
        assert both.load_line.ra_ac == pytest.approx(
            RA * (1.0 + GAMMA) ** 2)
        assert WARN_COUPLING_NEEDS_MODEL not in _codes(both)

    def test_the_model_column_is_the_stage_the_model_alone_gives(
            self, both: object, alone: object) -> None:
        beside = both.per_source[MODEL_TYPE_KOREN]
        single = alone.per_source[MODEL_TYPE_KOREN]
        assert beside.windings is not None
        assert beside.dist["thd"] == single.dist["thd"]
        assert beside.dist["pout_mw"] == single.dist["pout_mw"]
        assert beside.stage["gain"] == single.stage["gain"]

    def test_the_windings_change_the_figures(
            self, el84: Tuple[object, List[Dict]], both: object) -> None:
        """The stage beside the curves is not the one without windings."""
        plain = _engine(el84).analyze(_params(
            sources=[MODEL_TYPE_KOREN], ul_tap=None, cathode_winding=None))
        wound = both.per_source[MODEL_TYPE_KOREN].dist
        bare = plain.per_source[MODEL_TYPE_KOREN].dist
        assert wound["pout_mw"] != pytest.approx(bare["pout_mw"], rel=0.05)

    def test_the_curves_have_no_figures_and_say_why(
            self, both: object) -> None:
        measured = both.per_source[SOURCE_MEASUREMENTS]
        assert measured.dist is None
        assert measured.dist_error == DIST_ERR_STAGE_NEEDS_MODEL
        assert measured.stage is None and measured.windings is None
        assert not measured.sweep_amp and not measured.sweep_ra

    @pytest.mark.parametrize("sources", [BOTH, BOTH[::-1]])
    def test_the_line_on_the_plot_is_that_of_the_model(
            self, el84: Tuple[object, List[Dict]],
            sources: List[str]) -> None:
        result = _engine(el84).analyze(_params(sources=list(sources)))
        line = result.working_line
        assert line.intersections and all(
            KEY_GRID_CATHODE in p for p in line.intersections)
        assert line.hd["thd"] == result.per_source[
            MODEL_TYPE_KOREN].dist["thd"]

    def test_the_live_line_is_that_of_the_model_too(
            self, el84: Tuple[object, List[Dict]], both: object) -> None:
        line = _engine(el84).compute_working_line(_params())
        assert line.intersections and all(
            KEY_GRID_CATHODE in p for p in line.intersections)
        assert line.hd["thd"] == both.per_source[
            MODEL_TYPE_KOREN].dist["thd"]


class TestWhereTheOldRuleStillHolds:

    def test_the_curves_alone_drop_the_windings_as_a_whole(
            self, el84: Tuple[object, List[Dict]]) -> None:
        result = _engine(el84).analyze(_params(
            sources=[SOURCE_MEASUREMENTS], hd_method=HD_METHOD_DFT))
        measured = result.per_source[SOURCE_MEASUREMENTS]
        assert WARN_COUPLING_NEEDS_MODEL in _codes(result)
        assert result.load_line.ra_ac == RA
        assert measured.dist is not None and measured.windings is None

    def test_a_stage_without_windings_computes_every_source(
            self, el84: Tuple[object, List[Dict]]) -> None:
        plain = _params(ul_tap=None, cathode_winding=None)
        result = _engine(el84).analyze(plain)
        assert all(sr.dist is not None for sr in result.per_source.values())
        # every source can carry this stage: the line is that of the
        # FIRST ticked one — the curves, read by another method than
        # the model, with figures of their own
        on_curves, on_model = (result.per_source[name].dist
                               for name in BOTH)
        assert on_curves["thd"] != on_model["thd"]
        assert result.working_line.hd["thd"] == on_curves["thd"]
        live = _engine(el84).compute_working_line(plain)
        assert live.hd["thd"] == on_curves["thd"]
        assert all(KEY_GRID_CATHODE not in p
                   for p in result.working_line.intersections)

    def test_a_triode_carries_a_cathode_winding_on_its_curves(self) -> None:
        """No screen to move: both sources are the stage with the
        winding."""
        triode = quick_triode("12AU7")
        # a swing wide enough to hold three measured levels on the
        # drive axis, where the winding spreads them
        result = _engine(triode, is_triode=True).analyze(_params(
            ub=250.0, ug1_bias=-10.0, half_swing=9.0, ra=20.0,
            ug2_filter=None, ul_tap=None))
        assert result.load_line.ra_ac == pytest.approx(
            20.0 * (1.0 + GAMMA) ** 2)
        on_curves, on_model = (result.per_source[name].dist
                               for name in BOTH)
        assert on_curves is not None and on_model is not None
        # one stage read two ways, by two methods: the same order
        assert on_curves["thd"] == pytest.approx(on_model["thd"], rel=0.25)
        assert on_curves["pout_mw"] == pytest.approx(
            on_model["pout_mw"], rel=0.3)

    def test_a_pair_is_one_set_of_figures_on_the_ticked_model(
            self, el84: Tuple[object, List[Dict]]) -> None:
        result = _engine(el84).analyze(_params(
            circuit=CIRCUIT_PP, pp_raa=8.0, pp_ra_dc=0.15))
        assert WARN_COUPLING_NEEDS_MODEL not in _codes(result)
        assert result.pp_dist is not None


class TestAScreenResistorFollowsTheSameRule:

    @pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_SE_XFMR])
    def test_the_model_carries_it_and_the_curves_say_why_not(
            self, el84: Tuple[object, List[Dict]], circuit: str) -> None:
        result = _engine(el84).analyze(_params(
            circuit=circuit, ul_tap=None, cathode_winding=None,
            screen_resistor=SCREEN_RESISTOR_KOHM))
        by_model = result.per_source[MODEL_TYPE_KOREN]
        measured = result.per_source[SOURCE_MEASUREMENTS]
        assert WARN_SCREEN_RESISTOR_NEEDS_MODEL not in _codes(result)
        assert by_model.dist is not None and by_model.screen_feed
        assert measured.dist is None
        assert measured.dist_error == DIST_ERR_STAGE_NEEDS_MODEL

    def test_the_curves_alone_are_computed_without_it(
            self, el84: Tuple[object, List[Dict]]) -> None:
        result = _engine(el84).analyze(_params(
            sources=[SOURCE_MEASUREMENTS], ul_tap=None,
            cathode_winding=None, screen_resistor=SCREEN_RESISTOR_KOHM))
        assert WARN_SCREEN_RESISTOR_NEEDS_MODEL in _codes(result)
        assert result.per_source[SOURCE_MEASUREMENTS].dist is not None


class TestThePanelSaysIt:

    def test_the_reason_is_its_own_text(self) -> None:
        said = dist_error_html(DIST_ERR_STAGE_NEEDS_MODEL)
        assert said == t(f"amp.dist_err_{DIST_ERR_STAGE_NEEDS_MODEL}")
        assert said != t("amp.analysis_failed")

    def test_the_panel_names_the_source_without_figures_and_shows_the_other(
            self, qapp: QApplication,
            el84: Tuple[object, List[Dict]]) -> None:
        result = _engine(el84).analyze(_params())
        html = AmplifierTab().format_results_html(result)
        reason = t(f"amp.dist_err_{DIST_ERR_STAGE_NEEDS_MODEL}")
        assert (f"<b>{source_label(SOURCE_MEASUREMENTS)}</b>: {reason}"
                in html)
        # the detailed block is of the source that has figures, by name: the
        # model is the reference's, so with its tube
        assert "<b>Koren EL84</b><br>" in html
        thd = result.per_source[MODEL_TYPE_KOREN].dist["thd"]
        assert f"{thd:.2f}" in html

    def test_of_two_sources_with_figures_the_panel_says_whose_it_shows(
            self, qapp: QApplication,
            el84: Tuple[object, List[Dict]]) -> None:
        """... and the document beside them names the drive those were read at,
        not that of the model."""
        result = _engine(el84).analyze(_params(
            ul_tap=None, cathode_winding=None, half_swing=None))
        html = AmplifierTab().format_results_html(result)
        assert html.count(f"<b>{source_label(SOURCE_MEASUREMENTS)}</b><br>") == 1
        assert f"<b>{source_label(SOURCE_MEASUREMENTS)}</b>: " not in html and "<b>Koren EL84</b><br>" not in html
        swings = {name: source.dist["half_swing"] for name, source in result.per_source.items()}
        assert swing_shown(result) == swings[SOURCE_MEASUREMENTS] != swings[MODEL_TYPE_KOREN]

    def test_the_plots_take_the_sweeps_of_the_source_that_has_them(
            self, qapp: QApplication,
            el84: Tuple[object, List[Dict]]) -> None:
        result = _engine(el84).analyze(_params())
        tab = AmplifierTab()
        show_the_sweep(tab.thd_pout_plot, result)
        swept = result.per_source[MODEL_TYPE_KOREN]
        assert tab.thd_pout_plot.rows == list(swept.sweep_amp)
        assert tab.thd_pout_plot.source == MODEL_TYPE_KOREN
        show_the_sweep(tab.hd_ra_plot, result)
        assert tab.hd_ra_plot.rows == list(swept.sweep_ra)
        assert tab.hd_ra_plot.source == MODEL_TYPE_KOREN
