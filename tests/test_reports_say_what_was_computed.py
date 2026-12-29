"""The documents and the panel say what their figures were computed with.

- The header names the source the figures came from: of a pair the one
  the pair was computed on, be it a model or the measured curves.
- The uncertainty of S, R and K goes through the average of the runs to
  the page.
- The optimizer block carries the warnings the panel gave: a "best"
  point of two milliwatts is what a run without a power floor finds.
- With feedback on, the intermodulation and the load sweep are still
  those of the stage without the loop, and say so.
- A wider swing is advised only where the measured levels hold one.
"""

from __future__ import annotations

from html import escape
from types import SimpleNamespace
from typing import Dict, List

import pytest

from PySide6.QtWidgets import QApplication

import lm19.amp_summaries as amp_summaries
from app.amp_report_pdf import build_optimizer_html, figures_computed_on
from app.amplifier_report import (
    format_source_results,
    imd_line,
    optimizer_warning_texts,
)
from app.amplifier_tab import AmplifierTab
from app.report import build_report_lines
from i18n_setup import t
from lm19.amp_engine import AmpParams, AnalysisResult
from lm19.amp_engine import SourceResult
from lm19.amplifier import ResistiveLoadLine
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    CIRCUIT_SE,
    IMD_METHOD_CURVES,
    IMD_NA_FEW_LEVELS,
    IMD_NA_FEW_LEVELS_HELD,
)
from lm19.analysis import average_srk, estimate_srk_uncertainty, relative_uncertainty
from lm19.constants import MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS
from lm19.optimizer import (
    OPT_WARN_MIN_THD_NO_POWER_FLOOR,
    OptimizerConstraints,
    OptimizerResult,
    OptPoint,
)
from tests._plots import show_the_sweep

# ── module local constants ──
BIAS = -7.5
LEVEL_STEP_V = 1.5
NFB_DB = 20.0


class TestTheHeaderNamesWhatComputedTheFigures:

    def test_a_pair_by_its_own_source(self) -> None:
        result = AnalysisResult(
            per_source={SOURCE_MEASUREMENTS: SourceResult()},
            circuit=CIRCUIT_PP, pp_source=MODEL_TYPE_KOREN)
        assert figures_computed_on(result) == [MODEL_TYPE_KOREN]

    def test_a_single_ended_stage_by_its_sources(self) -> None:
        result = AnalysisResult(
            per_source={SOURCE_MEASUREMENTS: SourceResult(),
                        MODEL_TYPE_KOREN: SourceResult()},
            circuit=CIRCUIT_SE, pp_source=MODEL_TYPE_KOREN)
        assert figures_computed_on(result) == [SOURCE_MEASUREMENTS,
                                               MODEL_TYPE_KOREN]


class TestTheUncertaintyOfSRK:
    """From the estimate a measurement hands over to the table of the
    report: the keys are the estimate's own."""

    def _runs(self) -> List[Dict]:
        return [{"s": s, "r": r, "k": s * r,
                 "uncertainty": estimate_srk_uncertainty(s, r, 10.0, 0.5)}
                for s, r in ((10.0, 4.0), (12.0, 6.0))]

    def test_the_average_keeps_it(self) -> None:
        runs = self._runs()
        averaged = average_srk(runs)
        for key in ("s", "r", "k"):
            mean = sum(relative_uncertainty(run["uncertainty"], key)
                       for run in runs) / len(runs)
            assert relative_uncertainty(averaged["uncertainty"], key) == \
                pytest.approx(mean)

    def test_a_value_no_run_has_has_no_uncertainty(self) -> None:
        averaged = average_srk([{"s": 10.0, "r": None, "k": None,
                                  "uncertainty": {"s_rel": 0.02,
                                                  "r_rel": 0.07}}])
        assert averaged["uncertainty"] == {"s_rel": 0.02}

    def test_the_report_prints_it(self) -> None:
        averaged = average_srk(self._runs())
        text = "\n".join(line for _role, line in build_report_lines(
            "EL84", "X", srk=averaged))
        for key in ("s", "r", "k"):
            share = relative_uncertainty(averaged["uncertainty"], key)
            assert f" ±{share * 100:.0f} %" in text


class TestTheOptimizerBlockOfTheReport:

    @staticmethod
    def _result(**fields: object) -> OptimizerResult:
        # the point a run without a power floor found: two milliwatts
        best = OptPoint(ub=250.0, ug2=0.0, ug1=-7.0, ra=5.0, thd=0.4,
                        hd2=0.38, hd3=0.1, pout_mw=2.02, pa_mw=9000.0,
                        ia_0=36.0, ua_0=250.0, amp_class="A", max_swing=7.0,
                        half_swing=0.2)
        return OptimizerResult(best=best, pareto_front=[best], **fields)

    def test_it_says_what_the_panel_said(self) -> None:
        result = self._result(warning=OPT_WARN_MIN_THD_NO_POWER_FLOOR)
        html = build_optimizer_html(result, OptimizerConstraints(),
                                    at_the_best=False)
        said = optimizer_warning_texts(result, False)
        assert said == [t(f"amp.opt_warn_{OPT_WARN_MIN_THD_NO_POWER_FLOOR}")]
        assert f"⚠ {escape(said[0])}" in html

    def test_feedback_on_the_panel_is_said_too(self) -> None:
        html = build_optimizer_html(self._result(), OptimizerConstraints(),
                                    at_the_best=False, feedback=True)
        assert t("amp.opt_nfb_not_counted") in html

    def test_a_run_without_warnings_prints_none(self) -> None:
        html = build_optimizer_html(self._result(), OptimizerConstraints(),
                                    at_the_best=False)
        assert "⚠" not in html


class TestWithFeedbackOnTheIntermodulationSaysItHasNoLoop:

    IMD = {"imd2": 3.1, "imd3": 0.4, "half_swing": 2.0,
           "method": IMD_METHOD_CURVES, "levels": 5}

    def test_the_line(self) -> None:
        how = t("amp.imd_by_curves", n=5)
        assert t("amp.imd_without_loop", how=how) in imd_line(
            self.IMD, None, without_loop=True)[0]
        assert t("amp.imd_without_loop", how=how) not in imd_line(
            self.IMD, None)[0]

    def test_the_panel_passes_the_loop(self) -> None:
        dist = {"thd": 2.0, "hd2": 1.9, "hd3": 0.5, "half_swing": 2.0,
                "ia_0": 40.0, "ua_0": 150.0, "ug1_0": BIAS,
                "pout_mw": 300.0, "amp_class": "A"}
        source = SourceResult(dist=dist, imd=dict(self.IMD),
                              nfb={"nfb_db": NFB_DB, "gain_closed": 2.0,
                                   "gain_closed_db": 6.0, "zout_closed": 1.0,
                                   "df_closed": 8.0})
        without = t("amp.imd_without_loop", how=t("amp.imd_by_curves", n=5))
        assert without in format_source_results(source, 12.0)
        source.nfb = None
        assert without not in format_source_results(source, 12.0)


class TestTheAxisOfTheLoadSweep:

    @pytest.mark.parametrize("feedback, key", [
        (NFB_DB, "amp.axis_hd_thd_pct_no_nfb"), (None, "amp.axis_hd_thd_pct")])
    def test_it_says_the_sweep_has_no_loop(self, qapp: QApplication,
                                           feedback, key: str) -> None:
        tab = AmplifierTab()
        result = AnalysisResult(params=AmpParams(nfb_db=feedback))
        show_the_sweep(tab.hd_ra_plot, result)
        assert tab.hd_ra_plot.getAxis("left").labelText == t(key)
        show_the_sweep(tab.thd_pout_plot, result)
        assert tab.thd_pout_plot.getAxis("left").labelText == t(key)


class TestAHeldSwingIsNotAdvisedWider:
    """Too few levels inside a swing: a wider swing is the advice only
    where there is a wider one to take."""

    CROSSINGS = [{"ug1": BIAS + LEVEL_STEP_V * k, "ua": 150.0 - 20.0 * k,
                  "ia": 30.0 + 6.0 * k} for k in (-1, 0, 1)]

    @pytest.mark.parametrize("swing, clamped, reason", [
        (LEVEL_STEP_V, False, IMD_NA_FEW_LEVELS_HELD),   # the widest
        (LEVEL_STEP_V, True, IMD_NA_FEW_LEVELS_HELD),    # held to it
        (1.0, False, IMD_NA_FEW_LEVELS),                 # room to widen
    ])
    def test_the_reason(self, monkeypatch: pytest.MonkeyPatch,
                        swing: float, clamped: bool, reason: str) -> None:
        monkeypatch.setattr(amp_summaries, "compute_imd_on_curves", lambda *a, **k: None)
        dist = {"half_swing": swing, "manual_swing_clamped": clamped}
        stage = SimpleNamespace(
            params=AmpParams(ug1_bias=BIAS, half_swing=swing), bias=BIAS,
            points=[], line=ResistiveLoadLine(ub=300.0, ra=5.0), model=None,
            crossings=self.CROSSINGS)
        imd, why = amp_summaries.two_tones(stage, dist)
        assert imd is None and why == reason
