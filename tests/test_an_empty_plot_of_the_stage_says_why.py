"""The two plots of the stage: what stands on them, and what is said where
nothing does.

The plot over the swing was empty beside a panel full of figures — the levels
of the scan left no room to sweep, or the bias stood at the last of them, where
a model has figures all the same — and nothing told why. An emptied plot kept
the numbers of the stage before on its axes and the readout of its curves under
the cursor, and a power of milliwatts was read against "Pout, W (x0.001)".
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Optional

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6.QtWidgets import QApplication

from app.amplifier_report import dist_error_html, method_label, why_no_load_sweep, why_no_swing_sweep
from app.amplifier_tab import AmplifierTab
from app.plot_axes import EmptyPlot
from i18n_setup import t
from lm19.amp_engine import AmplifierEngine, AmpParams, AnalysisResult
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    DIST_ERR_FEW_INTERSECTIONS,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    MIN_SWEEP_SWING_V,
    SWEEP_SWING_HELD,
)
from lm19.amp_result import LoadSweep
from lm19.constants import MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS
from lm19.label_formats import NO_VALUE
from lm19.optimizer import OptimizerResult, OptPoint
from lm19.tube_sim import load_model

EL84 = load_model("EL84")
SCREEN_V, UB_V = 250.0, 250.0
LOWEST_V = -16.0
SCAN_SID, MODEL_SID = 0, 1
MODEL_ONLY = [MODEL_TYPE_KOREN]
BOTH = [SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN]


def _scan(ua_max: int = 300) -> List[Dict]:
    return [{"ua": float(ua), "ug1": float(level), "ug2": SCREEN_V,
             "series_id": SCAN_SID,
             "ia": round(float(EL84.ia(ua, level, SCREEN_V)), 3),
             "ig2": round(float(EL84.ig2(ua, level, SCREEN_V)), 3)}
            for level in np.arange(LOWEST_V, 0.01, 1.0)
            for ua in range(10, ua_max + 1, 10)]


@pytest.fixture(scope="module")
def engine() -> AmplifierEngine:
    """A scan and the model of its tube beside it, as the program keeps it."""
    made = AmplifierEngine()
    made.set_data(_scan(), series_models={MODEL_SID: EL84},
                  series_model_parents={MODEL_SID: SCAN_SID})
    return made


def _params(circuit: str = CIRCUIT_SE, **fields: object) -> AmpParams:
    return AmpParams(**{**dict(
        circuit=circuit, ub=UB_V, ug1_bias=-7.0, ra=5.2, ra_dc=0.2, pp_raa=8.0,
        cf_rk=2.2, cf_rl=10.0, ug2_filter=SCREEN_V, series_id=SCAN_SID), **fields})


@pytest.fixture
def tab(qapp: QApplication) -> Iterator[AmplifierTab]:
    tab = AmplifierTab()
    tab.resize(1200, 500)
    yield tab
    tab.close()


def _notes(plot: pg.PlotWidget) -> List[str]:
    return [item.toPlainText() for item in plot.getPlotItem().items
            if isinstance(item, pg.TextItem)]


def _numbered(plot: pg.PlotWidget) -> List[bool]:
    return [plot.getAxis(side).style["showValues"]
            for side in ("left", "bottom", "right")]


def _curve(plot: pg.PlotWidget, name: str) -> pg.PlotDataItem:
    (found,) = [item for item in plot.listDataItems() if item.name() == name]
    return found


def _figures(result: AnalysisResult) -> Optional[Dict]:
    return result.pp_dist or next(iter(result.per_source.values())).dist


# ── the sweep over the swing ──────────────────────────────────────────

class TestOnAModelTheSweepReachesTheStageOfThePanel:

    @pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_SE_XFMR, CIRCUIT_CF, CIRCUIT_PP])
    @pytest.mark.parametrize("fields", [
        # the last level on either side: the levels leave the signal no room
        dict(ug1_bias=LOWEST_V + 4.0, half_swing=9.0), dict(ug1_bias=0.0),
        dict(ug1_bias=0.0, half_swing=4.0),
        # and a swing past the end of the levels
        dict(ug1_bias=-7.0, half_swing=9.0),
    ], ids=["deep", "at 0 V", "at 0 V, set", "past 0 V"])
    def test_whatever_the_levels_leave_it(
            self, engine: AmplifierEngine, circuit: str, fields: Dict) -> None:
        """The panel had its 3 V about a bias at the last level, the plot
        nothing; set to 9 V, it was marked beside a curve that ended at 7."""
        result = engine.analyze(_params(
            circuit, sources=MODEL_ONLY, hd_method=HD_METHOD_DFT, amp_steps=7, **fields))
        figures = _figures(result)
        assert figures is not None
        rows = sorted(next(iter(result.per_source.values())).sweep_amp, key=lambda row: row["half_swing"])
        # (most curves have a row at the swing of the panel; a longer one has it
        # between two of its own)
        before = [row for row in rows if row["half_swing"] <= figures["half_swing"] * (1.0 + 1e-9)][-1]
        behind = [row for row in rows if row["half_swing"] >= figures["half_swing"] * (1.0 - 1e-9)][0]
        least, most = sorted((before["thd"], behind["thd"]))
        assert least * (1.0 - 1e-6) <= figures["thd"] <= most * (1.0 + 1e-6)

    def test_measured_curves_end_it_where_they_end(self, engine: AmplifierEngine) -> None:
        rows = engine.analyze(_params(half_swing=9.0)).per_source[SOURCE_MEASUREMENTS].sweep_amp
        assert max(row["half_swing"] for row in rows) == pytest.approx(7.0)


# ── the plots ─────────────────────────────────────────────────────────

class TestThePlots:

    def test_a_stage_without_figures_gives_its_reason(
            self, tab: AmplifierTab, engine: AmplifierEngine) -> None:
        tab.render(engine.analyze(_params()))
        assert _notes(tab.thd_pout_plot) == [] and all(_numbered(tab.thd_pout_plot))
        result = engine.analyze(_params(ug1_bias=-22.0))
        source = result.per_source[SOURCE_MEASUREMENTS]
        why = dist_error_html(source.dist_error, source.dist_error_params)
        tab.render(result)
        for plot, empty in ((tab.thd_pout_plot, "amp.no_swing_sweep"),
                            (tab.hd_ra_plot, "msg.Ra_sweep_empty")):
            assert _notes(plot) == [t(empty, reason=why)]
            assert not any(_numbered(plot)), "numbers of the stage before"
        # ... and with the next one the axes are back, about its curves
        tab.render(engine.analyze(_params()))
        for plot in (tab.thd_pout_plot, tab.hd_ra_plot):
            assert not any(why in note for note in _notes(plot)) and all(_numbered(plot))
        view = tab.thd_pout_plot.getViewBox()
        view.updateAutoRange()      # (as the next painting does)
        assert view.viewRange()[0][1] >= 7.0

    def test_loads_that_were_all_left_out_say_for_what(
            self, tab: AmplifierTab, engine: AmplifierEngine) -> None:
        """"No sweep over the load to show", it was: the reason stood in the
        panel alone."""
        result = engine.analyze(_params(ug1_bias=-3.0, half_swing=9.0))
        source = result.per_source[SOURCE_MEASUREMENTS]
        assert source.sweep_ra == [] and set(source.ra_left_out) == {SWEEP_SWING_HELD}
        assert source.sweep_amp and source.amp_left_out == []
        tab.render(result)
        assert _notes(tab.hd_ra_plot) == [t("msg.Ra_sweep_empty", reason=t(
            "msg.Ra_sweep_left_out", reasons=t("amp.left_out_swing_held")))]
        assert _notes(tab.thd_pout_plot) == []

    def test_but_the_reason_of_the_stage_itself_goes_first(self) -> None:
        """A stage with no figures of its own holds no swing at any load
        either, and "the curves do not hold the swing" was said of a line that
        crossed two of them."""
        left_out = [SWEEP_SWING_HELD] * 3
        for why in (why_no_load_sweep, why_no_swing_sweep):
            assert why(LoadSweep(method=HD_METHOD_5POINT, left_out=left_out, dist_error=DIST_ERR_FEW_INTERSECTIONS,
                                 dist_error_params={"n": "2", "ua_max": "300"})) == dist_error_html(
                DIST_ERR_FEW_INTERSECTIONS, {"n": "2", "ua_max": "300"})
            assert t("amp.left_out_swing_held") in why(LoadSweep(method=HD_METHOD_5POINT, left_out=left_out))

    def test_a_method_that_has_too_few_levels_is_named(
            self, tab: AmplifierTab, engine: AmplifierEngine) -> None:
        """A volt from the last level the panel reads the stage by 5-point:
        the one asked for reads no swing of it and no load - and the curves
        hold that swing."""
        result = engine.analyze(_params(
            CIRCUIT_SE_XFMR, ug1_bias=-1.0, half_swing=1.0, hd_method=HD_METHOD_CHEBYSHEV))
        source = result.per_source[SOURCE_MEASUREMENTS]
        assert source.dist is not None and source.method_used != HD_METHOD_CHEBYSHEV
        assert source.sweep_amp == source.sweep_ra == []
        tab.render(result)
        method = method_label(HD_METHOD_CHEBYSHEV)
        assert _notes(tab.thd_pout_plot) == [t("amp.no_swing_sweep", reason=t(
            "amp.no_swing_sweep_few_levels", method=method,
            volts=f"{MIN_SWEEP_SWING_V:g}"))]
        assert _notes(tab.hd_ra_plot) == [t("msg.Ra_sweep_empty", reason=t(
            "msg.Ra_sweep_method_reads_none", method=method))]

    @pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_PP])
    def test_nor_is_a_spectrum_the_curves_have_not(
            self, tab: AmplifierTab, engine: AmplifierEngine, circuit: str) -> None:
        """DFT asked of the measured curves is 5-point."""
        result = engine.analyze(_params(circuit, hd_method=HD_METHOD_DFT))
        source = result.per_source[SOURCE_MEASUREMENTS]
        source.sweep_amp = []
        tab.render(result)
        (said,) = _notes(tab.thd_pout_plot)
        assert method_label(HD_METHOD_5POINT) in said
        assert method_label(HD_METHOD_DFT) not in said

    def test_swings_that_were_all_left_out(
            self, tab: AmplifierTab, engine: AmplifierEngine) -> None:
        result = engine.analyze(_params())
        source = result.per_source[SOURCE_MEASUREMENTS]
        source.sweep_amp, source.amp_left_out = [], [SWEEP_SWING_HELD]
        tab.render(result)
        assert _notes(tab.thd_pout_plot) == [t("amp.no_swing_sweep", reason=t(
            "amp.no_swing_sweep_left_out", reasons=t("amp.left_out_swing_held")))]

    def test_each_of_two_sources_has_a_reason_of_its_own(
            self, tab: AmplifierTab, engine: AmplifierEngine) -> None:
        result = engine.analyze(_params(sources=BOTH, ug1_bias=-22.0))
        measured, model = result.per_source.values()
        assert measured.dist is None and model.dist is not None
        model.sweep_amp, model.amp_left_out = [], [SWEEP_SWING_HELD]
        tab.render(result)
        (said,) = _notes(tab.thd_pout_plot)
        assert said.splitlines() == [
            f"{t('amp.source_measurements')}: " + t("amp.no_swing_sweep", reason=(
                dist_error_html(measured.dist_error, measured.dist_error_params))),
            "Koren EL84: " + t("amp.no_swing_sweep", reason=t(
                "amp.no_swing_sweep_left_out", reasons=t("amp.left_out_swing_held")))]

    def test_a_sweep_of_one_point_can_be_seen(
            self, tab: AmplifierTab, engine: AmplifierEngine) -> None:
        """A line of one point is no line."""
        result = engine.analyze(_params())
        source = result.per_source[SOURCE_MEASUREMENTS]
        name = t("amp.legend_thd")
        tab.render(result)
        assert _curve(tab.thd_pout_plot, name).opts["symbol"] is None
        source.sweep_amp = source.sweep_amp[-1:]
        tab.render(result)
        assert _curve(tab.thd_pout_plot, name).opts["symbol"] is not None
        (power,) = tab.thd_pout_plot.power_view.addedItems
        assert power.opts["symbol"] is not None
        lowest, _highest = tab.thd_pout_plot.getViewBox().viewRange()[1]
        assert lowest >= 0.0, "a distortion below zero"

    def test_the_readouts_leave_with_the_curves(
            self, tab: AmplifierTab, engine: AmplifierEngine) -> None:
        shown = engine.analyze(_params())
        for then in (lambda: tab.render(engine.analyze(_params(ug1_bias=-8.0))),
                     lambda: tab.render(engine.analyze(_params(ug1_bias=-22.0))),
                     tab.clear):
            tab.render(shown)
            tips = (tab.thd_pout_plot.readout, tab.hd_ra_plot.readout)
            for tip in tips:
                tip.show_at(3.0, 5.0, "THD=20.67%")
                assert not tip.isHidden()
            then()
            assert all(tip.isHidden() for tip in tips)

    @pytest.mark.parametrize("then", ["another front", "none"])
    def test_that_of_the_optimizer_too(self, tab: AmplifierTab, then: str) -> None:
        point = OptPoint(
            ub=250.0, ug2=250.0, ug1=-7.0, ra=5.0, thd=2.0, hd2=1.9, hd3=0.6,
            pout_mw=4000.0, pa_mw=11000.0, ia_0=45.0, ua_0=245.0, amp_class="A",
            max_swing=7.0, half_swing=5.0)
        front = OptimizerResult(grid_points=[point], pareto_front=[point], best=point)
        tab.render_pareto(front)
        tab.pareto_plot.readout.show_at(4.0, 2.0, "THD=2.00%")
        if then == "none":
            tab.forget_pareto()
        else:
            tab.render_pareto(front)
        assert tab.pareto_plot.readout.isHidden()

    def test_milliwatts_are_read_in_watts(
            self, tab: AmplifierTab, engine: AmplifierEngine) -> None:
        """The axis is of watts, and so are its numbers."""
        result = engine.analyze(_params())
        for rows in (result.per_source[SOURCE_MEASUREMENTS].sweep_amp,
                     result.per_source[SOURCE_MEASUREMENTS].sweep_ra):
            for row in rows:
                row["pout_mw"] *= 1e-3
        tab.render(result)
        for plot in (tab.thd_pout_plot, tab.hd_ra_plot):
            axis = plot.getAxis("right")
            axis.setRange(0.0, 0.004)
            assert axis.autoSIPrefixScale == 1.0
            assert "x0.001" not in axis.labelString()


class TestAnEmptyPlot:

    @pytest.fixture
    def plot(self, qapp: QApplication) -> Iterator[pg.PlotWidget]:
        plot = pg.PlotWidget()
        plot.resize(600, 400)
        yield plot
        plot.close()

    def test_its_note_stands_in_the_middle_in_the_lines_it_has_room_for(
            self, plot: pg.PlotWidget) -> None:
        empty = EmptyPlot(plot)
        empty.say("a long reason " * 30)
        (note,) = [item for item in plot.getPlotItem().items if isinstance(item, pg.TextItem)]
        assert (note.pos().x(), note.pos().y()) == (0.5, 0.5)
        view = plot.getViewBox()
        assert note.textItem.textWidth() < view.width()
        before = note.textItem.textWidth()
        view.resize(view.width() / 2.0, view.height())
        assert note.textItem.textWidth() == pytest.approx(before / 2.0)

    def test_the_range_set_by_hand_stays_over_a_new_curve(
            self, plot: pg.PlotWidget) -> None:
        """A plot that was not empty keeps the look the user gave it."""
        empty = EmptyPlot(plot)
        plot.setXRange(2.0, 3.0, padding=0.0)
        empty.has_curves()
        assert plot.getViewBox().viewRange()[0] == pytest.approx([2.0, 3.0])
        assert not plot.getViewBox().autoRangeEnabled()[0]
        # ... and one that was follows its curves
        empty.say()
        empty.has_curves()
        assert plot.getViewBox().autoRangeEnabled()[0]


# ── the table of the sources ──────────────────────────────────────────

class TestTheSourcesCompared:

    @staticmethod
    def _rows(html: str) -> Dict[str, List[str]]:
        """The cells of the table by the name of their row."""
        table = html.split("<table", 1)[1].split("</table>")[0]
        rows = [row.replace("</td>", "").replace("</b>", "").split("<td>")[1:]
                for row in table.split("<tr>")[2:]]
        return {row[0].replace("<b>", ""): [cell.replace("</tr>", "") for cell in row[1:]]
                for row in rows}

    def test_two_swings_are_two_stages(
            self, tab: AmplifierTab, engine: AmplifierEngine) -> None:
        """Left to themselves the curves were read at 1 V and the model at 3,
        and the table called the difference "Pout +715 %"."""
        html = tab.render(engine.analyze(_params(sources=BOTH, ug1_bias=0.0 - 1.0, ra=5.2,
                                                 circuit=CIRCUIT_SE_XFMR, half_swing=3.0)))
        rows = self._rows(html)
        swings = rows[t("amp.half_swing_v")]
        assert swings == ["±1.00", "±3.00", ""]
        for name in ("HD2, %", "HD3, %", "THD, %", "Pout, W"):
            assert rows[name][-1] == NO_VALUE, name
        # what no swing enters is compared still
        assert rows["Gain"][-1].endswith("%")
        assert t("amp.sources_at_other_swings") in html

    def test_one_swing_is_compared(
            self, tab: AmplifierTab, engine: AmplifierEngine) -> None:
        html = tab.render(engine.analyze(_params(sources=BOTH, half_swing=5.0)))
        rows = self._rows(html)
        assert rows[t("amp.half_swing_v")] == ["±5.00", "±5.00", ""]
        for name in ("HD2, %", "THD, %", "Pout, W", "Gain"):
            assert rows[name][-1].endswith("%"), name
        assert t("amp.sources_at_other_swings") not in html
