"""A fitted model belongs to the series it was fitted to.

Several tubes share one plot: the current scan, overlays of saved
measurements, the points of fitted models. A model answers for the
series it was fitted to and for no other — picked by its type alone, the
model of the first tube analysed the second one, silently. What a series
is (a triode, a pentode, a pentode in triode connection) is read off its
own data: the scan-setup widgets describe the run being armed next.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Dict, List, Tuple
from unittest.mock import MagicMock, create_autospec

import pytest

from app.amp_control_panel import AmpControlPanel
from app.plot_manager import PlotManager
from lm19.amp_engine import (
    PP_LINE_CURVES,
    PP_LINE_MODEL,
    WARN_COUPLING_NEEDS_MODEL,
    WARN_DFT_NO_MODEL,
    WARN_MODEL_FALLBACK,
    AmplifierEngine,
    AmpParams,
)
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    DIST_ERR_STAGE_NEEDS_MODEL,
    HD_METHOD_AUTO,
    HD_METHOD_DFT_PP,
    PP_COMPOSITE_METHODS,
)
from lm19.constants import (
    MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_KOREN,
    SOURCE_MEASUREMENTS,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.tube_model_base import (
    ScreenOnAnodeModel,
    model_as_measured,
    screen_offset,
)
from lm19.tube_sim import ScanGrid, load_model, quick_pentode, quick_triode
from tests._plots import plot_manager

pytestmark = [pytest.mark.smoke_analysis, pytest.mark.usefixtures("qapp")]

# series on the plot: two measured tubes and the models fitted to them
PENTODE_SID, TRIODE_SID = 0, 1
PENTODE_MODEL_SID, TRIODE_MODEL_SID = 2, 3
SECOND_FIT_SID = 5
SCREEN_V = 250.0


@pytest.fixture(scope="module")
def tubes() -> Dict[str, Tuple[object, List[Dict]]]:
    return {TOPOLOGY_PENTODE: quick_pentode("EL84"),
            TOPOLOGY_TRIODE: quick_triode("12AU7")}


def _tagged(points: List[Dict], sid: int) -> List[Dict]:
    return [dict(p, series_id=sid) for p in points]


def _engine(tubes, *, models: Dict[int, object],
            parents: Dict[int, int], is_triode: bool = False,
            ) -> AmplifierEngine:
    engine = AmplifierEngine()
    engine.set_data(
        _tagged(tubes[TOPOLOGY_PENTODE][1], PENTODE_SID)
        + _tagged(tubes[TOPOLOGY_TRIODE][1], TRIODE_SID),
        series_labels={}, srk=None, is_triode=is_triode,
        series_models=models, series_model_parents=parents)
    return engine


def _both_fitted(tubes, **kwargs: object) -> AmplifierEngine:
    return _engine(
        tubes,
        models={PENTODE_MODEL_SID: tubes[TOPOLOGY_PENTODE][0],
                TRIODE_MODEL_SID: tubes[TOPOLOGY_TRIODE][0]},
        parents={PENTODE_MODEL_SID: PENTODE_SID,
                 TRIODE_MODEL_SID: TRIODE_SID}, **kwargs)


class TestTheModelOfASeries:

    def test_each_series_gets_its_own_model(self, tubes) -> None:
        engine = _both_fitted(tubes)
        assert engine.model_for_source(
            MODEL_TYPE_KOREN, AmpParams(series_id=PENTODE_SID)
        ) is tubes[TOPOLOGY_PENTODE][0]
        assert engine.model_for_source(
            MODEL_TYPE_KOREN, AmpParams(series_id=TRIODE_SID)
        ) is tubes[TOPOLOGY_TRIODE][0]

    def test_the_order_of_fitting_does_not_decide(self, tubes) -> None:
        engine = _engine(
            tubes,
            models={TRIODE_MODEL_SID: tubes[TOPOLOGY_TRIODE][0],
                    PENTODE_MODEL_SID: tubes[TOPOLOGY_PENTODE][0]},
            parents={TRIODE_MODEL_SID: TRIODE_SID,
                     PENTODE_MODEL_SID: PENTODE_SID})
        assert engine.model_for_source(
            MODEL_TYPE_KOREN, AmpParams(series_id=PENTODE_SID)
        ) is tubes[TOPOLOGY_PENTODE][0]

    def test_a_series_without_a_fit_has_no_model(self, tubes) -> None:
        engine = _engine(
            tubes, models={PENTODE_MODEL_SID: tubes[TOPOLOGY_PENTODE][0]},
            parents={PENTODE_MODEL_SID: PENTODE_SID})
        assert engine.model_for_source(
            MODEL_TYPE_KOREN, AmpParams(series_id=TRIODE_SID)) is None
        assert engine.models_for_series(TRIODE_SID) == {}
        assert list(engine.models_for_series(PENTODE_SID)) == [
            MODEL_TYPE_KOREN]

    def test_the_points_of_a_model_are_analysed_with_it(self, tubes) -> None:
        engine = _both_fitted(tubes)
        for source in (SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN):
            assert engine.model_for_source(
                source, AmpParams(series_id=TRIODE_MODEL_SID)
            ) is tubes[TOPOLOGY_TRIODE][0]

    def test_a_measured_series_has_no_model_of_its_own(self, tubes) -> None:
        engine = _both_fitted(tubes)
        assert engine.model_for_source(
            SOURCE_MEASUREMENTS, AmpParams(series_id=PENTODE_SID)) is None

    def test_the_latest_fit_of_a_type_answers(self, tubes) -> None:
        second = quick_pentode("EL84")[0]
        engine = _engine(
            tubes,
            models={PENTODE_MODEL_SID: tubes[TOPOLOGY_PENTODE][0],
                    SECOND_FIT_SID: second},
            parents={PENTODE_MODEL_SID: PENTODE_SID,
                     SECOND_FIT_SID: PENTODE_SID})
        assert engine.model_for_source(
            MODEL_TYPE_KOREN, AmpParams(series_id=PENTODE_SID)) is second

    def test_models_of_one_series_are_siblings(self, tubes) -> None:
        """Analysing the points of one model, another model fitted to
        the same series may be asked for."""
        other = MagicMock(model_type=MODEL_TYPE_DEMPWOLF)
        engine = _engine(
            tubes,
            models={PENTODE_MODEL_SID: tubes[TOPOLOGY_PENTODE][0],
                    SECOND_FIT_SID: other},
            parents={PENTODE_MODEL_SID: PENTODE_SID,
                     SECOND_FIT_SID: PENTODE_SID})
        assert engine.model_for_source(
            MODEL_TYPE_DEMPWOLF, AmpParams(series_id=PENTODE_MODEL_SID)
        ) is other

    def test_no_series_named_means_the_current_scan(self, tubes) -> None:
        engine = _both_fitted(tubes)
        assert engine.model_for_source(
            MODEL_TYPE_KOREN, AmpParams()) is tubes[TOPOLOGY_PENTODE][0]
        assert engine.model_for_source(
            SOURCE_MEASUREMENTS, AmpParams()) is None

    def test_a_model_of_unknown_origin_serves_only_itself(self, tubes) -> None:
        engine = _engine(
            tubes, models={PENTODE_MODEL_SID: tubes[TOPOLOGY_PENTODE][0]},
            parents={})
        assert engine.model_for_source(
            MODEL_TYPE_KOREN, AmpParams(series_id=PENTODE_SID)) is None
        assert engine.model_for_source(
            MODEL_TYPE_KOREN, AmpParams(series_id=PENTODE_MODEL_SID)
        ) is tubes[TOPOLOGY_PENTODE][0]

    def test_a_fitted_model_is_named_by_its_type(self, tubes) -> None:
        model = tubes[TOPOLOGY_PENTODE][0]
        fitted = dataclasses.replace(
            model, koren=dataclasses.replace(model.koren, kg1=1.07 * model.koren.kg1))
        engine = _engine(tubes, models={PENTODE_MODEL_SID: fitted},
                         parents={PENTODE_MODEL_SID: PENTODE_SID})
        assert engine.models_for_series(PENTODE_SID) == {
            MODEL_TYPE_KOREN: MODEL_TYPE_KOREN.capitalize()}
        stage = AmpParams(series_id=PENTODE_SID, sources=[MODEL_TYPE_KOREN])
        assert engine.reference_tubes(stage) == {}

    def test_a_model_of_the_reference_is_named_with_its_tube(self, tubes) -> None:
        """A KT88 laid over the scan of an EL84: its figures were headed
        "EL84 ... Koren", and the KT88 was named nowhere."""
        engine = _engine(
            tubes, models={PENTODE_MODEL_SID: load_model("KT88"),
                           TRIODE_MODEL_SID: load_model("ECL82_triode")},
            parents={PENTODE_MODEL_SID: PENTODE_SID, TRIODE_MODEL_SID: TRIODE_SID})
        assert engine.models_for_series(PENTODE_SID) == {MODEL_TYPE_KOREN: "Koren KT88"}
        # the list of all the models names them by the same rule (the last
        # of a kind stands for it)
        assert engine.available_models() == {MODEL_TYPE_KOREN: "Koren ECL82 triode"}
        assert engine.models_for_series(TRIODE_SID) == {MODEL_TYPE_KOREN: "Koren ECL82 triode"}
        stage = AmpParams(series_id=PENTODE_SID, ub=250.0, ra=5.0, ug1_bias=-8.0,
                          half_swing=3.0, amp_steps=2, ra_steps=2, pa_max=100.0,
                          sources=[SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN])
        for circuit in (CIRCUIT_SE, CIRCUIT_PP):
            result = engine.analyze(dataclasses.replace(stage, circuit=circuit, pp_raa=8.0))
            assert result.reference_tubes == {MODEL_TYPE_KOREN: "KT88"}, circuit


class TestTheAnalysisTakesIt:

    @staticmethod
    def _stage(sid: int, **fields: object) -> AmpParams:
        base: Dict[str, object] = dict(
            circuit=CIRCUIT_SE, ub=250.0, ra=20.0, ug1_bias=-8.0,
            half_swing=3.0, series_id=sid, sources=[MODEL_TYPE_KOREN],
            pa_max=100.0, amp_steps=2, ra_steps=2)
        base.update(fields)
        return AmpParams(**base)

    def test_the_second_tube_is_not_analysed_with_the_first_model(
        self, tubes,
    ) -> None:
        """The triode at 250 V and -8 V of grid rests at a few
        milliamps; the pentode model would have it at tens."""
        result = _both_fitted(tubes).analyze(self._stage(TRIODE_SID))
        source = result.per_source[MODEL_TYPE_KOREN]
        triode, pentode = tubes[TOPOLOGY_TRIODE][0], tubes[TOPOLOGY_PENTODE][0]
        rest = source.dist["ia_0"]
        ua = source.dist["ua_0"]
        assert abs(rest - triode.ia(ua, -8.0)) < 1.0
        assert pentode.ia(ua, -8.0, SCREEN_V) - rest > 5.0
        assert not source.model_fallback

    def test_a_source_without_a_model_says_so(self, tubes) -> None:
        engine = _engine(
            tubes, models={PENTODE_MODEL_SID: tubes[TOPOLOGY_PENTODE][0]},
            parents={PENTODE_MODEL_SID: PENTODE_SID})
        result = engine.analyze(self._stage(TRIODE_SID))
        source = result.per_source[MODEL_TYPE_KOREN]
        assert source.model_fallback
        assert WARN_MODEL_FALLBACK in {w["code"] for w in source.warnings}


class TestTheKindOfTubeIsReadOffItsPoints:
    """A cathode winding acts on the measured curves of a triode and
    needs a model for a pentode: the flag that came with the data (the
    lamp picked for the next scan) must not decide which one this is."""

    @staticmethod
    def _wound(sid: int) -> AmpParams:
        return AmpParams(
            circuit=CIRCUIT_SE_XFMR, ub=250.0, ra=20.0, ra_dc=0.3,
            ug1_bias=-8.0, half_swing=3.0, series_id=sid,
            sources=[SOURCE_MEASUREMENTS], pa_max=100.0,
            cathode_winding=0.15, ug2_filter=None, amp_steps=2, ra_steps=2)

    @staticmethod
    def _codes(result: object) -> set:
        return {w["code"] for w in
                result.per_source[SOURCE_MEASUREMENTS].warnings}

    @pytest.mark.parametrize("flag", [True, False])
    def test_a_triode_series_is_a_triode(self, tubes, flag: bool) -> None:
        engine = _engine(tubes, models={}, parents={}, is_triode=flag)
        codes = self._codes(engine.analyze(self._wound(TRIODE_SID)))
        assert WARN_COUPLING_NEEDS_MODEL not in codes

    @pytest.mark.parametrize("flag", [True, False])
    def test_a_pentode_series_is_a_pentode(self, tubes, flag: bool) -> None:
        engine = _engine(tubes, models={}, parents={}, is_triode=flag)
        codes = self._codes(engine.analyze(self._wound(PENTODE_SID)))
        assert WARN_COUPLING_NEEDS_MODEL in codes

    @pytest.mark.parametrize("flag", [True, False])
    def test_without_points_the_flag_holds(self, flag: bool) -> None:
        engine = AmplifierEngine()
        engine.set_data([], is_triode=flag)
        assert engine._triode(AmpParams()) is flag


class TestAPairTakesTheSourceTicked:

    @staticmethod
    def _pair(*sources: str, **fields: object) -> AmpParams:
        base: Dict[str, object] = dict(
            circuit=CIRCUIT_PP, ub=300.0, pp_raa=8.0, ug1_bias=-11.0,
            half_swing=6.0, hd_method=HD_METHOD_AUTO, series_id=PENTODE_SID,
            sources=list(sources), ug2_filter=SCREEN_V, pa_max=100.0,
            amp_steps=2)
        base.update(fields)
        return AmpParams(**base)

    def test_a_ticked_model_computes_the_pair(self, tubes) -> None:
        result = _both_fitted(tubes).analyze(
            self._pair(SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN))
        assert result.pp_source == MODEL_TYPE_KOREN
        assert result.pp_dist["method"] == HD_METHOD_DFT_PP
        codes = {w["code"] for w in
                 result.per_source[SOURCE_MEASUREMENTS].warnings}
        assert WARN_DFT_NO_MODEL not in codes

    def test_the_measurements_alone_compute_it_on_the_curves(
        self, tubes,
    ) -> None:
        result = _both_fitted(tubes).analyze(self._pair(SOURCE_MEASUREMENTS))
        assert result.pp_source == SOURCE_MEASUREMENTS
        assert result.pp_dist["method"] in PP_COMPOSITE_METHODS
        assert result.pp_dist["method"] != HD_METHOD_DFT_PP

    def test_the_model_of_another_tube_does_not(self, tubes) -> None:
        engine = _engine(
            tubes, models={TRIODE_MODEL_SID: tubes[TOPOLOGY_TRIODE][0]},
            parents={TRIODE_MODEL_SID: TRIODE_SID})
        result = engine.analyze(
            self._pair(SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN))
        assert result.pp_source == SOURCE_MEASUREMENTS

    def test_the_live_line_follows_the_same_rule(self, tubes) -> None:
        engine = _both_fitted(tubes)
        on_model = engine.compute_working_line(
            self._pair(SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN))
        on_curves = engine.compute_working_line(
            self._pair(SOURCE_MEASUREMENTS))
        assert on_model.pp_line_source == PP_LINE_MODEL
        assert on_curves.pp_line_source == PP_LINE_CURVES

    def test_the_results_name_what_the_pair_was_computed_on(
        self, tubes,
    ) -> None:

        from app.amplifier_tab import AmplifierTab, source_label
        from i18n_setup import t

        assert source_label(SOURCE_MEASUREMENTS) == t(
            "amp.source_measurements")
        assert source_label(MODEL_TYPE_KOREN) == (
            MODEL_TYPE_KOREN.capitalize())
        engine = _both_fitted(tubes)
        tab = AmplifierTab()
        try:
            for sources in ((SOURCE_MEASUREMENTS,),
                            (SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN)):
                result = engine.analyze(self._pair(*sources))
                html = tab.format_results_html(result)
                assert t("amp.pp_source_line", source=source_label(
                    result.pp_source, result.reference_tubes)) in html
            # (the model of these tests is the reference's own)
            assert t("amp.pp_source_line", source="Koren EL84") in html
        finally:
            tab.close()

    @pytest.mark.parametrize("model, circuit, limit, whose", [
        ("KT88", CIRCUIT_SE, "35", "KT88"), ("KT88", CIRCUIT_PP, "35", "KT88"),
        # the tube of the stage: the limit of the panel
        ("EL84", CIRCUIT_SE, "11", ""), ("6550", CIRCUIT_SE, "11", "EL84"),
        # a system of a tube of two, and a tube the cards have variants of
        ("ECL82_pentode", CIRCUIT_SE, "7", "ECL82P"), ("12AX7", CIRCUIT_SE, "1", "ECC83")])
    def test_a_model_of_another_tube_is_held_to_its_own_card(
            self, tubes, model: str, circuit: str, limit: str, whose: str) -> None:
        """61 W of a KT88 beside the 12 W of the EL84 it was laid over read
        as five times too much."""
        import pyqtgraph as pg

        from app.amplifier_tab import AmplifierTab
        from i18n_setup import t
        from lm19.config import load_lamps
        from lm19.tube_reference import cards_of_a_model

        cards = load_lamps()
        engine = _engine(tubes, models={PENTODE_MODEL_SID: load_model(model)},
                         parents={PENTODE_MODEL_SID: PENTODE_SID})
        # (a limit the user has set on the panel, not that of the card)
        result = engine.analyze(AmpParams(
            circuit=circuit, ub=250.0, ra=5.0, pp_raa=8.0, ug1_bias=-8.0, half_swing=3.0, amp_steps=3,
            ra_steps=3, series_id=PENTODE_SID, pa_max=11.0, show_gzp=True, sources=[MODEL_TYPE_KOREN]))
        tab = AmplifierTab()
        tab.set_cards(lambda name: cards_of_a_model(name, cards), lambda: "EL84")
        try:
            html = tab.render(result)
            assert re.findall(r"([\d.]+) ?W max", html)[0] == limit, html
            assert (t("amp.limits_of_the_model", tube=whose) in html) is (whose not in ("", "EL84"))
            assert (t("amp.limits_not_of_the_model", tube="EL84", model=model) in html) is (whose == "EL84")
            # ... and so is the line of the limit on the plot of the loads
            lines = [item.value() for item in tab.hd_ra_plot.getPlotItem().items
                     if isinstance(item, pg.InfiniteLine) and item.angle == 0 and item.value()]
            # (a 12AX7 is cut off at this bias: it has no power to be drawn)
            assert lines == ([float(limit)] if circuit == CIRCUIT_SE and model != "12AX7" else [])
        finally:
            tab.close()

    def test_the_window_gives_the_tab_the_cards(self, window) -> None:
        window.amplifier.card.hold_the_analysis()
        tab = window.amplifier_tab
        assert tab._tube_of_the_limits() == window.lamp_combo.currentText() != ""
        assert [card.pa_max for card in tab._cards_of_a_model("KT88")] == [35.0]

    def test_every_place_of_the_tab_names_the_tube_of_a_reference_model(
        self, tubes,
    ) -> None:
        """A KT88 over the scan of an EL84: the legends of both plots, the
        readouts under the crosshair, the notes of the load plot, the table
        and the warnings — a figure of a KT88 is called so at each."""
        import pyqtgraph as pg

        from app.amplifier_tab import AmplifierTab, source_label

        engine = _engine(tubes, models={PENTODE_MODEL_SID: load_model("KT88")},
                         parents={PENTODE_MODEL_SID: PENTODE_SID})
        stage = AmpParams(
            circuit=CIRCUIT_SE, ub=250.0, ra=5.0, ug1_bias=-8.0, half_swing=3.0,
            series_id=PENTODE_SID, pa_max=100.0, amp_steps=3, ra_steps=3,
            sources=[MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS])
        result = engine.analyze(stage)
        assert all(sr.dist for sr in result.per_source.values())
        result.per_source[MODEL_TYPE_KOREN].warnings.append({"code": WARN_DFT_NO_MODEL})
        tab = AmplifierTab()
        try:
            tab.render(result)
            for plot in (tab.thd_pout_plot, tab.hd_ra_plot):
                names = [label.text for _item, label in plot.getPlotItem().legend.items]
                assert any("[Koren KT88]" in name for name in names), names
                assert not any("[Koren]" in name for name in names), names
            row = {"hd2": 1.0, "hd3": 0.5, "thd": 1.2, "pout_mw": 900.0}
            assert "[Koren KT88]" in tab.thd_pout_plot.readout_text(3.0, row)
            assert "[Koren KT88]" in tab.hd_ra_plot.readout_text(5.0, row)
            assert any(text.startswith("[Koren KT88] ")
                       for text in tab.collect_warnings(result))
            notes = [item.textItem.toPlainText()
                     for item in tab.hd_ra_plot.getPlotItem().items
                     if isinstance(item, pg.TextItem)]
            tagged = [note for note in notes if "[" in note]
            assert tagged and all("[Koren KT88]" in note for note in tagged), notes
            html = tab.format_results_html(result)
            assert ">Koren KT88</th>" in html
            assert f">{source_label(SOURCE_MEASUREMENTS)}</th>" in html
            # one without figures says so under its name
            none = result.per_source[MODEL_TYPE_KOREN]
            none.dist, none.dist_error = None, DIST_ERR_STAGE_NEEDS_MODEL
            assert "<b>Koren KT88</b>: " in tab.format_results_html(result)
            # another run takes the names of its own sources
            fitted = engine.analyze(dataclasses.replace(
                stage, sources=[SOURCE_MEASUREMENTS]))
            tab.render(fitted)
            plots = tab.thd_pout_plot, tab.hd_ra_plot
            assert [plot._reference_tubes for plot in plots] == [{}, {}] == [fitted.reference_tubes] * 2
            # and an empty panel those of none
            for plot in plots:
                plot._reference_tubes = {MODEL_TYPE_KOREN: "KT88"}
            tab.clear()
            assert [plot._reference_tubes for plot in plots] == [{}, {}]
        finally:
            tab.close()


# ── the plot manager keeps the link ──

def _manager() -> PlotManager:
    """A manager that keeps its books and draws nothing."""
    silent = ("refresh_lamp_combos", "refresh_ug2_combos", "render_all", "_render_transfer",
              "_render_curves", "_apply_ua_visibility")
    return plot_manager(_get_display_points=MagicMock(return_value=[]),
                        **{name: MagicMock() for name in silent})


def _point(sid: int, ug2: float, ua: float = 100.0) -> Dict:
    return {"ua": ua, "ug1": -5.0, "ia": 10.0, "ug2": ug2,
            "series_id": sid}


def _with_models() -> PlotManager:
    """Scan 0 and overlay 1, each with a model fitted to it."""
    pm = _manager()
    for sid in (0, 1, 2, 3):
        pm.points.append(_point(sid, SCREEN_V))
        pm.series_labels[sid] = f"series {sid}"
        pm.series_colors[sid] = "#000000"
        pm.series_ug2_track[sid] = False
    pm.series_models = {2: object(), 3: object()}
    pm.series_grids = {2: object(), 3: object()}
    pm.series_model_parents = {2: 0, 3: 1}
    return pm


def _series(pm: PlotManager) -> set:
    return {p["series_id"] for p in pm.points}


class TestTheModeOfASeries:

    def test_no_screen_voltage_is_a_triode(self) -> None:
        pm = _manager()
        pm.points = [_point(4, 0.0), _point(4, 0.0, ua=200.0)]
        assert pm.series_topology(4) == TOPOLOGY_TRIODE

    def test_a_screen_of_its_own_is_a_pentode(self) -> None:
        pm = _manager()
        pm.points = [_point(4, SCREEN_V)]
        pm.series_ug2_track[4] = False
        assert pm.series_topology(4) == TOPOLOGY_PENTODE

    def test_a_screen_that_follows_the_anode_is_triode_connected(
        self,
    ) -> None:
        pm = _manager()
        pm.points = [_point(4, 100.0), _point(4, 200.0, ua=200.0)]
        pm.series_ug2_track[4] = True
        assert pm.series_topology(4) == TOPOLOGY_TRIODE_CONNECTED

    @pytest.mark.parametrize("lamp_is_triode", [True, False])
    def test_the_lamp_picked_for_the_next_scan_does_not_decide(
        self, lamp_is_triode: bool,
    ) -> None:
        pm = _manager()
        pm.is_triode = lamp_is_triode
        pm.points = [_point(4, SCREEN_V), _point(5, 0.0)]
        pm.series_ug2_track[4] = False
        assert pm.series_topology(4) == TOPOLOGY_PENTODE
        assert pm.series_topology(5) == TOPOLOGY_TRIODE

    def test_each_series_by_its_own_points(self) -> None:
        pm = _manager()
        pm.points = [_point(4, SCREEN_V), _point(5, 0.0)]
        assert pm.series_topology(5) == TOPOLOGY_TRIODE


class TestAModelLivesAsLongAsItsSeries:

    def test_models_of_a_series_are_found(self) -> None:
        pm = _with_models()
        assert pm.series.models_of([0]) == {2}
        assert pm.series.models_of([0, 1]) == {2, 3}
        assert pm.series.models_of([7]) == set()

    def test_dropping_takes_everything_the_model_put_on_the_plot(
        self,
    ) -> None:
        pm = _with_models()
        assert pm.drop_models_of([0]) == {2}
        assert _series(pm) == {0, 1, 3}
        for store in (pm.series_labels, pm.series_colors,
                      pm.series_ug2_track):
            assert set(store) == {0, 1, 3}
        assert set(pm.series_models) == {3}
        assert set(pm.series_grids) == {3}
        assert pm.series_model_parents == {3: 1}
        pm.renderer.remove_series_items.assert_called_once_with({2})

    def test_nothing_to_drop_touches_nothing(self) -> None:
        pm = _with_models()
        assert pm.drop_models_of([7]) == set()
        assert _series(pm) == {0, 1, 2, 3}
        pm.renderer.remove_series_items.assert_not_called()

    def test_clearing_series_removes_their_models(self) -> None:
        pm = _with_models()
        pm.clear_series([1])
        assert _series(pm) == {0, 2}
        assert pm.series_model_parents == {2: 0}
        assert set(pm.series_models) == {2}
        assert pm.renderer.remove_series_items.call_args[0][0] == {1, 3}

    def test_removing_a_model_series_forgets_its_link(self) -> None:
        pm = _with_models()
        pm.clear_series([2])
        assert pm.series_model_parents == {3: 1}
        assert _series(pm) == {0, 1, 3}

    def test_clearing_all_forgets_every_link(self) -> None:
        pm = _with_models()
        pm._update_amplifier_tab = MagicMock()
        pm.clear_all()
        assert pm.series_model_parents == {} and pm.series_models == {}

    def test_new_overlays_keep_only_the_models_of_the_scan(self) -> None:
        """Every overlay is replaced: the model fitted to one of them
        goes, whether its own series id is taken again or not."""
        pm = _with_models()
        pm.replace_overlay_series(
            [_point(1, SCREEN_V)], {1: "another tube"}, {1: "#111111"},
            {1: False})
        assert set(pm.series_models) == {2}
        assert pm.series_model_parents == {2: 0}
        assert set(pm.series_grids) == {2}


class TestTheAnalysisIsFedWithTheLink:

    @staticmethod
    def _fed(pm: PlotManager) -> Tuple[MagicMock, MagicMock]:
        engine = create_autospec(AmplifierEngine, instance=True)
        panel = create_autospec(AmpControlPanel, instance=True)
        # a signal of the class is a descriptor: what emits is the instance's
        panel.settings_changed = MagicMock()
        panel.selected_series_id.return_value = 1
        engine.models_for_series.return_value = {}
        engine.available_models.return_value = {}
        pm.w = {"amp_engine": engine, "amp_control_panel": panel}
        pm._update_amplifier_tab()
        return engine, panel

    def test_the_engine_gets_the_parents(self) -> None:
        pm = _with_models()
        engine, _panel = self._fed(pm)
        assert engine.set_data.call_args.kwargs[
            "series_model_parents"] is pm.series_model_parents

    def test_the_current_scan_is_offered_without_a_label(self) -> None:
        pm = _with_models()
        del pm.series_labels[0]
        _engine_, panel = self._fed(pm)
        labels = panel.set_series_items.call_args[0][0]
        assert set(labels) == {0, 1, 2, 3}
        assert labels[1] == "series 1" and labels[0]

    def test_the_sources_offered_are_those_of_the_series_chosen(
        self,
    ) -> None:
        pm = _with_models()
        engine, panel = self._fed(pm)
        engine.models_for_series.assert_called_with(1)
        panel.set_available_models.assert_called_once_with(
            engine.models_for_series.return_value)

    @pytest.mark.parametrize("act", ["clear", "clear_all"])
    def test_removing_data_feeds_the_engine_again(self, act: str) -> None:
        pm = _with_models()
        engine = create_autospec(AmplifierEngine, instance=True)
        engine.models_for_series.return_value = {}
        pm.w = {"amp_engine": engine}
        {"clear": lambda: pm.clear_series([1]),
         "clear_all": pm.clear_all}[act]()
        assert engine.set_data.call_count == 1
        fed = engine.set_data.call_args[0][0]
        assert 1 not in {p["series_id"] for p in fed}

    def test_removing_the_series_of_the_maps_redraws_them(self) -> None:
        pm = _with_models()
        calc = MagicMock()
        calc.currentData.return_value = 1
        pm.w = {"lamp_calc_combo": calc}
        pm.clear_series([1])
        pm.render_all.assert_called_once_with()
        pm.render_all.reset_mock()
        calc.currentData.return_value = 0
        pm.clear_series([3])
        pm.render_all.assert_not_called()


# ── a pentode model of a triode-connected scan ──

class TestAModelReadAsItWasMeasured:

    OFFSET = 12.0

    @pytest.fixture(scope="class")
    def tracked(self) -> Tuple[object, List[Dict]]:
        model, _points = quick_pentode("EL84")
        grid = ScanGrid(ua=(50.0, 300.0, 50.0), ug1=(-12.0, -4.0, 4.0),
                        ug2=None, ug2_track_ua=True, ug2_offset=self.OFFSET)
        return model, model.generate_scan(grid)

    def test_the_offset_is_read_off_the_scan(self, tracked) -> None:
        _model, points = tracked
        assert screen_offset(points) == pytest.approx(self.OFFSET)
        assert screen_offset([]) == 0.0

    def test_the_offset_is_the_median_of_the_readings(self) -> None:
        """A real scan reads the screen with noise and an outlier or
        two: neither end of the readings is the offset."""
        readings = (5.0, 11.9, 12.0, 12.1, 40.0)
        points = [{"ua": 100.0, "ug2": 100.0 + off} for off in readings]
        assert screen_offset(points) == pytest.approx(12.0)

    def test_a_pentode_model_of_a_tracked_scan_is_pinned(
        self, tracked,
    ) -> None:
        model, points = tracked
        read = model_as_measured(model, TOPOLOGY_TRIODE_CONNECTED, points)
        assert isinstance(read, ScreenOnAnodeModel)
        assert read.pentode_model is model
        assert read.topology == TOPOLOGY_TRIODE
        assert read.model_type == model.model_type
        for point in points:
            # whatever screen voltage it is asked with
            for asked in (0.0, SCREEN_V):
                assert read.ia(point["ua"], point["ug1"], asked) == (
                    pytest.approx(point["ia"], rel=1e-9, abs=1e-9))
        # ... which a fixed screen voltage does not give
        far = [p for p in points if p["ua"] <= 100.0 and p["ug1"] >= -4.0]
        assert far and all(
            abs(model.ia(p["ua"], p["ug1"], SCREEN_V) - p["ia"]) > 5.0
            for p in far)

    def test_arrays_are_read_along_the_same_line(self, tracked) -> None:
        import numpy as np

        model, points = tracked
        read = ScreenOnAnodeModel(model, self.OFFSET)
        ua = np.array([p["ua"] for p in points])
        ug1 = np.array([p["ug1"] for p in points])
        assert np.allclose(read.ia_array(ua, ug1, SCREEN_V),
                           [p["ia"] for p in points])
        assert read.ig2(200.0, -8.0) == pytest.approx(
            model.ig2(200.0, -8.0, 200.0 + self.OFFSET))

    @pytest.mark.parametrize("topology", [TOPOLOGY_PENTODE, TOPOLOGY_TRIODE])
    def test_a_series_measured_otherwise_keeps_the_model(
        self, tracked, topology: str,
    ) -> None:
        model, points = tracked
        assert model_as_measured(model, topology, points) is model

    def test_a_triode_model_needs_no_pinning(self, tracked) -> None:
        _model, points = tracked
        triode = quick_triode("12AU7")[0]
        assert model_as_measured(
            triode, TOPOLOGY_TRIODE_CONNECTED, points) is triode

    def test_the_analysis_rests_the_tube_where_the_scan_has_it(
        self, tracked,
    ) -> None:
        """Read at the median screen voltage of the scan the same model
        rests the tube at a fraction of the measured current."""
        model, points = tracked
        read = model_as_measured(model, TOPOLOGY_TRIODE_CONNECTED, points)
        engine = AmplifierEngine()
        engine.set_data(_tagged(points, 0), series_labels={}, srk=None,
                        is_triode=False, series_models={1: read},
                        series_model_parents={1: 0})
        result = engine.analyze(AmpParams(
            circuit=CIRCUIT_SE_XFMR, ub=250.0, ra=5.0, ra_dc=0.1,
            ug1_bias=-8.0, half_swing=3.0, series_id=0,
            sources=[model.model_type], pa_max=100.0, amp_steps=2,
            ra_steps=2))
        dist = result.per_source[model.model_type].dist
        measured = model.ia(dist["ua_0"], -8.0, dist["ua_0"] + self.OFFSET)
        assert dist["ia_0"] == pytest.approx(measured, rel=0.05)
        assert 0.0 < dist["thd"] < 70.0


class TestWhatTheEngineKeepsBetweenFeeds:

    def test_the_measurements_of_no_named_series_run_on_the_points(
        self, tubes,
    ) -> None:
        """A model kept under the id of the series itself answers when
        that series is named — not for an analysis that names none."""
        model = tubes[TOPOLOGY_PENTODE][0]
        engine = _engine(tubes, models={PENTODE_SID: model}, parents={})
        assert engine.model_for_source(
            SOURCE_MEASUREMENTS, AmpParams()) is None
        assert engine.model_for_source(
            SOURCE_MEASUREMENTS, AmpParams(series_id=PENTODE_SID)) is model

    def test_new_data_is_judged_anew(self, tubes) -> None:
        """The same series id may hold another tube after the next
        feed: what was learnt about the old one must not stay."""
        engine = AmplifierEngine()
        engine.set_data(_tagged(tubes[TOPOLOGY_TRIODE][1], 1),
                        is_triode=False)
        assert engine._triode(AmpParams(series_id=1)) is True
        engine.set_data(_tagged(tubes[TOPOLOGY_PENTODE][1], 1),
                        is_triode=False)
        assert engine._triode(AmpParams(series_id=1)) is False

    def test_the_parents_are_replaced_with_the_data(self, tubes) -> None:
        engine = _both_fitted(tubes)
        engine.set_data(_tagged(tubes[TOPOLOGY_PENTODE][1], PENTODE_SID),
                        series_models={
                            PENTODE_MODEL_SID: tubes[TOPOLOGY_PENTODE][0]})
        assert engine.model_for_source(
            MODEL_TYPE_KOREN, AmpParams(series_id=PENTODE_SID)) is None
