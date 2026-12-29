"""Messages and tooltips of the amplifier panel say what is the case.

* The notice about tube B of a pair named a span of "0.0 V".
* A cathode follower read off measured curves was told to scan finer,
  where only a model helps.
* A sweep without a model told the log of its fallback from DFT at
  every point — a hundred times an analysis.
* Seven spin boxes of the optimizer had no tooltip, and a combo with
  check boxes replaced its explanation with the summary of its choice.
"""

from __future__ import annotations

import logging
from operator import attrgetter
from typing import Dict, List, Tuple

import pytest

from PySide6.QtWidgets import QApplication

import app.amp_results_text as amp_results_text
import lm19.amp_figures as amp_figures
import lm19.amplifier.sweeps as sweeps
from app.amp_control_panel import AmpControlPanel
from app.amp_results_text import pair_html
from app.amplifier_report import dist_error_html
from app.checkable_combo import CheckableComboBox
from i18n_setup import t
from lm19.amp_engine import AmplifierEngine, AmpParams, AnalysisResult
from lm19.amplifier import ResistiveLoadLine
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUITS,
    DIST_ERR_FOLLOWER_SPARSE,
    DIST_ERR_SPARSE_DATA,
    HD_METHOD_5POINT,
    HD_METHOD_DFT,
)
from lm19.amplifier.distortion import KEY_TAIL_SPAN_V
from lm19.constants import MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS
from tests._ui_probe import tooltip_complaints

TUBE = "EL84"
UB = 300.0
UG2_SCAN = 250.0
NO_PA_LIMIT_W = 1000.0


def _engine(el84: Tuple[object, List[Dict]],
            with_model: bool) -> AmplifierEngine:
    model, points = el84
    engine = AmplifierEngine()
    engine.set_data(points, series_labels={}, srk=None, is_triode=False,
                    series_models={0: model} if with_model else None)
    return engine


def _params(circuit: str, **fields: object) -> AmpParams:
    base: Dict[str, object] = dict(
        circuit=circuit, ub=UB, ug1_bias=-7.5, half_swing=1.0, ra=5.2,
        pp_raa=8.0, ug2_filter=UG2_SCAN, hd_method=HD_METHOD_5POINT,
        series_id=0, sources=[SOURCE_MEASUREMENTS], pa_max=NO_PA_LIMIT_W,
        amp_steps=6, ra_steps=3)
    base.update(fields)
    return AmpParams(**base)


# ── the notice about tube B ───────────────────────────────────────────

class TestTheNoticeAboutTheTailHasASpanToName:

    @pytest.fixture
    def pair(self, qapp: QApplication,
             el84: Tuple[object, List[Dict]]) -> AnalysisResult:
        result = _engine(el84, with_model=False).analyze(
            _params(CIRCUIT_PP, ug1_bias=-9.0, half_swing=3.0))
        assert result.pp_dist is not None
        return result

    def _said(self, pair: AnalysisResult, span: float) -> bool:
        pair.pp_dist[KEY_TAIL_SPAN_V] = span
        return t("amp.pp_tail_notice", span=f"{span:.1f}") in (
            pair_html(pair, pair.params))

    def test_a_span_that_prints_as_zero_is_not_told(
            self, pair: AnalysisResult) -> None:
        below = amp_results_text.TAIL_SPAN_SHOWN_V - 0.001
        assert f"{below:.1f}" == "0.0"
        assert not self._said(pair, below)
        assert not self._said(pair, 0.0)

    def test_the_smallest_span_told_prints_as_a_tenth(
            self, pair: AnalysisResult) -> None:
        shown = amp_results_text.TAIL_SPAN_SHOWN_V
        assert f"{shown:.1f}" == "0.1"
        assert self._said(pair, shown)
        assert self._said(pair, 2.4)


# ── a follower read off measured curves ───────────────────────────────

class TestAFollowerOnCurvesIsToldToFitAModel:

    def _error(self, el84: Tuple[object, List[Dict]], circuit: str,
               with_model: bool, **fields: object) -> object:
        result = _engine(el84, with_model).analyze(_params(
            circuit, cf_rk=3.0, cf_rl=10.0, **fields))
        return result.per_source[SOURCE_MEASUREMENTS]

    def test_too_few_levels_in_its_swing_is_its_own_reason(
            self, el84: Tuple[object, List[Dict]]) -> None:
        source = self._error(el84, CIRCUIT_CF, with_model=False)
        assert source.dist is None
        assert source.dist_error == DIST_ERR_FOLLOWER_SPARSE

    def test_another_stage_keeps_the_common_reason(
            self, el84: Tuple[object, List[Dict]]) -> None:
        # a swing that holds one measured level of a 1.5 V grid
        source = self._error(el84, CIRCUIT_SE, with_model=False,
                             half_swing=0.6)
        assert source.dist is None
        assert source.dist_error == DIST_ERR_SPARSE_DATA

    def test_a_follower_with_a_model_has_figures(
            self, el84: Tuple[object, List[Dict]]) -> None:
        source = self._error(el84, CIRCUIT_CF, with_model=True,
                             hd_method=HD_METHOD_DFT)
        assert source.dist is not None

    def test_a_follower_that_has_a_model_is_not_told_to_fit_one(
            self, el84: Tuple[object, List[Dict]],
            monkeypatch: pytest.MonkeyPatch) -> None:
        engine = _engine(el84, with_model=True)
        real = amp_figures.figures_of_one_tube

        def refused(*args: object, **kwargs: object) -> Tuple:
            figures = real(*args, **kwargs)
            assert figures.dist is not None
            return figures._replace(dist=None, error=DIST_ERR_SPARSE_DATA)

        monkeypatch.setattr(amp_figures, "figures_of_one_tube", refused)
        result = engine.analyze(_params(
            CIRCUIT_CF, cf_rk=3.0, cf_rl=10.0, hd_method=HD_METHOD_DFT))
        source = result.per_source[SOURCE_MEASUREMENTS]
        assert source.dist_error == DIST_ERR_SPARSE_DATA

    def test_the_panel_shows_that_text(self) -> None:
        assert dist_error_html(DIST_ERR_FOLLOWER_SPARSE) == t(
            f"amp.dist_err_{DIST_ERR_FOLLOWER_SPARSE}")
        assert dist_error_html(DIST_ERR_FOLLOWER_SPARSE) != t(
            "amp.analysis_failed")


# ── the log of a sweep ────────────────────────────────────────────────

SWEEPS_WITH_A_METHOD = {
    "sweep_amplitude": lambda points, method: sweeps.sweep_amplitude(
        points, ResistiveLoadLine(UB, 3.0), -8.0, ug2_filter=UG2_SCAN,
        steps=8, hd_method=method),
    "sweep_ra": lambda points, method: sweeps.sweep_ra(
        points, UB, ra_min=2.0, ra_max=4.0, ug1_bias=-8.0, half_swing=4.0,
        ug2_filter=UG2_SCAN, steps=8, hd_method=method),
}


class TestASweepFallsBackOnceNotAtEveryPoint:

    @pytest.mark.parametrize("name", sorted(SWEEPS_WITH_A_METHOD))
    def test_the_log_has_it_once(
            self, el84: Tuple[object, List[Dict]],
            caplog: pytest.LogCaptureFixture, name: str) -> None:
        with caplog.at_level(logging.WARNING, logger=sweeps.__name__):
            rows = SWEEPS_WITH_A_METHOD[name](el84[1], HD_METHOD_DFT)
        assert len(rows) >= 3
        said = [r for r in caplog.records
                if "without a model" in r.getMessage()]
        assert len(said) == 1, name

    @pytest.mark.parametrize("name", sorted(SWEEPS_WITH_A_METHOD))
    def test_the_rows_are_those_of_the_five_point_sweep(
            self, el84: Tuple[object, List[Dict]], name: str) -> None:
        sweep = SWEEPS_WITH_A_METHOD[name]
        assert sweep(el84[1], HD_METHOD_DFT) == sweep(
            el84[1], HD_METHOD_5POINT)

    def test_a_sweep_with_its_own_method_says_nothing(
            self, el84: Tuple[object, List[Dict]],
            caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING, logger=sweeps.__name__):
            for sweep in SWEEPS_WITH_A_METHOD.values():
                sweep(el84[1], HD_METHOD_5POINT)
        assert not [r for r in caplog.records
                    if "without a model" in r.getMessage()]

    def test_with_a_model_the_method_stays(
            self, el84: Tuple[object, List[Dict]]) -> None:
        assert sweeps._method_of_sweep(HD_METHOD_DFT, el84[0]) == (
            HD_METHOD_DFT)
        assert sweeps._method_of_sweep(HD_METHOD_DFT, None) == (
            HD_METHOD_5POINT)
        assert sweeps._method_of_sweep(HD_METHOD_5POINT, None) == (
            HD_METHOD_5POINT)


# ── tooltips ──────────────────────────────────────────────────────────

class TestEveryControlOfThePanelHasATooltip:

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_whatever_the_circuit(
            self, qapp: QApplication, circuit: str) -> None:
        panel = AmpControlPanel()
        combo = panel.circuit_combo
        index = combo.findData(circuit)
        assert index >= 0
        combo.setCurrentIndex(index)
        assert tooltip_complaints(panel, key_prefixes=("amp.", "tip.")) == []

    @pytest.mark.parametrize("fields, key", [
        (("sweeps.ul_sweep_min_spin", "sweeps.ul_sweep_max_spin"),
         "amp.ul_sweep_range_tip"),
        (("sweeps.ul_sweep_steps_spin",), "amp.ul_sweep_steps_tip"),
        (("optimizer.opt_ub_min_spin", "optimizer.opt_ub_max_spin"), "amp.opt_ub_range_tip"),
        (("optimizer.opt_ug2_min_spin", "optimizer.opt_ug2_max_spin"), "amp.opt_ug2_range_tip"),
    ])
    def test_the_sweep_and_range_fields_say_what_they_are(
            self, qapp: QApplication, fields: Tuple[str, ...],
            key: str) -> None:
        panel = AmpControlPanel()
        for name in fields:
            assert attrgetter(name)(panel).toolTip() == t(key), name

class TestACheckableComboKeepsItsExplanation:

    def test_the_summary_stands_under_it(self, qapp: QApplication) -> None:
        combo = CheckableComboBox(placeholder="Sources")
        combo.setToolTip("what the list is for")
        combo.set_string_items([("a", "first"), ("b", "second")])
        tip = combo.toolTip()
        assert tip.startswith("what the list is for")
        assert tip.endswith(combo._summary_text())
        assert tip != combo._summary_text()

    def test_it_follows_the_choice(self, qapp: QApplication) -> None:
        combo = CheckableComboBox(placeholder="Sources")
        combo.setToolTip("what the list is for")
        combo.set_string_items([("a", "first"), ("b", "second")])
        before = combo.toolTip()
        combo.set_all_checked(False)
        after = combo.toolTip()
        assert after != before
        assert after.startswith("what the list is for")
        assert after.endswith(combo._summary_text())

    def test_set_after_the_items_it_is_shown_at_once(
            self, qapp: QApplication) -> None:
        combo = CheckableComboBox(placeholder="Sources")
        combo.set_string_items([("a", "first")])
        assert combo.toolTip() == combo._summary_text()
        combo.setToolTip("what the list is for")
        assert combo.toolTip() == (
            "what the list is for\n\n" + combo._summary_text())

    def test_without_one_the_summary_is_all(self, qapp: QApplication) -> None:
        combo = CheckableComboBox(placeholder="Sources")
        combo.set_string_items([("a", "first")])
        assert combo.toolTip() == combo._summary_text()

    def test_the_sources_of_the_panel_keep_theirs(
            self, qapp: QApplication) -> None:
        panel = AmpControlPanel()
        panel.set_available_models({MODEL_TYPE_KOREN: "Koren fit"})
        tip = panel.data_source_combo.toolTip()
        assert tip.startswith(t("amp.data_source_tip"))
        assert tip.endswith(panel.data_source_combo._summary_text())
