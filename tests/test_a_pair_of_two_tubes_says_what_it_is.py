"""A pair of two different tubes says what its figures are, and of both.

A push-pull pair of two different tubes is computed on their measured
curves whatever source is ticked — no tube model computes such a pair.
The panel still said "Pair computed on: Koren"; DFT asked for it fell
back "without a fitted model" with the models fitted; the advice for a
scan past the curves was to fit a model, which a pair of two tubes does
not use; and the rest current and the anode dissipation were those of
tube A alone — tube B, 27 % hotter in the field, and the difference of
the two rest currents (it flows through the transformer) were not shown.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
from unittest.mock import MagicMock

import pytest

from app import amp_results_text, amplifier_report, optimize_worker
from app.amplifier_report import (
    swing_lines,
    pair_dissipation_line,
    pair_screen_line,
    screen_dissipation_text,
    tube_b_dissipation_line,
)
from app.main_window import MainWindow
from i18n_setup import t
from lm19.amp_engine import (
    ENGINE_ERR_PP_NO_TUBE_B,
    WARN_DFT_NO_MODEL,
    WARN_DFT_PAIR_OF_TWO,
    WARN_PP_ANODE_BEYOND_SCAN,
    WARN_PP_ANODE_BEYOND_SCAN_OF_TWO,
    WARN_PP_METHOD_ON_CURVES,
    WARN_PP_ON_CURVES_OF_TWO,
    WARN_REST_BEYOND_SCAN,
    WARN_REST_BEYOND_SCAN_OF_TWO,
    AmplifierEngine,
    AmpParams,
)
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
)
from lm19.amplifier.distortion import (
    KEY_IA_MEAN_TUBE_B,
    KEY_IQ_TUBE_B,
    KEY_PA_AVG_TUBE_B,
)
from lm19.config import find_lamp
from lm19.constants import MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS
from lm19.tube_sim import quick_pentode, quick_triode
from tests._fixtures import calls_of


# ── module local constants ──
UB = 250.0
BIAS = -8.0
RAA = 40.0
RA_DC = 0.1
SWING = 5.0
NO_PA_LIMIT_W = 1000.0
PA_MAX_W = 2.75
TUBE_B_SID = 5
# tube B draws this much more than A at every point: another tube
B_HOTTER = 1.27
# a scan that ends below the supply: the anodes swing past it
SHORT_SCAN_UA = 230.0


@pytest.fixture(scope="module")
def triode() -> Tuple[object, List[Dict]]:
    return quick_triode("12AU7")


def _engine(points: List[Dict], model: Optional[object],
            b_factor: Optional[float] = B_HOTTER) -> AmplifierEngine:
    engine = AmplifierEngine()
    # (points of no series are taken for those of every one)
    data = [dict(p, series_id=0) for p in points]
    if b_factor is not None:
        data += [dict(p, series_id=TUBE_B_SID, ia=b_factor * p["ia"])
                 for p in points]
    engine.set_data(data, series_labels={}, srk=None, is_triode=True,
                    series_models={0: model} if model is not None else None)
    return engine


def _pair(two_tubes: bool = True, **overrides: object) -> AmpParams:
    fields: Dict[str, object] = dict(
        circuit=CIRCUIT_PP, ub=UB, ug1_bias=BIAS, pp_raa=RAA,
        pp_ra_dc=RA_DC, half_swing=SWING, hd_method=HD_METHOD_5POINT,
        series_id=0, sources=[SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN],
        pa_max=NO_PA_LIMIT_W)
    if two_tubes:
        fields.update(pp_matched=False, pp_tube_b_sid=TUBE_B_SID)
    fields.update(overrides)
    return AmpParams(**fields)


def _codes(result: object) -> List[str]:
    return [w["code"] for source in result.per_source.values()
            for w in source.warnings]


class TestWhatThePairIsComputedOn:

    def test_two_tubes_are_computed_on_their_curves_and_say_so(
            self, triode) -> None:
        model, points = triode
        result = _engine(points, model).analyze(_pair())
        assert result.pp_source == SOURCE_MEASUREMENTS
        assert WARN_PP_ON_CURVES_OF_TWO in _codes(result)

    def test_one_tube_with_its_model_is_computed_on_the_model(
            self, triode) -> None:
        """The control: the model ticked is used where it can be."""
        model, points = triode
        result = _engine(points, model, b_factor=None).analyze(
            _pair(two_tubes=False, hd_method=HD_METHOD_DFT))
        assert result.pp_source == MODEL_TYPE_KOREN
        assert not {WARN_PP_ON_CURVES_OF_TWO, WARN_PP_METHOD_ON_CURVES} & set(
            _codes(result))

    @pytest.mark.parametrize("method", [HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV])
    def test_a_method_of_the_curves_reads_them_whatever_is_ticked(
            self, triode, method: str) -> None:
        """The figures were those of the curves to the last digit, under
        "Pair computed on: Koren"."""
        model, points = triode
        engine = _engine(points, model, b_factor=None)
        ticked = engine.analyze(_pair(two_tubes=False, hd_method=method))
        plain = engine.analyze(_pair(two_tubes=False, hd_method=method,
                                     sources=[SOURCE_MEASUREMENTS]))
        assert ticked.pp_dist["thd"] == plain.pp_dist["thd"]
        assert ticked.pp_source == plain.pp_source == SOURCE_MEASUREMENTS
        html = TestThePanelOfThePair._html(ticked)
        assert t("amp.pp_source_line", source=t("amp.source_measurements")) in html
        # ... and what the tick has come to
        assert t("amp.warn_pp_method_on_curves", source="Koren",
                 method=amplifier_report.method_label(method)) in html
        assert WARN_PP_METHOD_ON_CURVES not in _codes(plain)

    def test_the_line_on_the_plot_asks_nothing_of_the_model(self) -> None:
        """Two pentodes read without their screens: the panel computed the
        pair on their curves, and the line asked for a screen voltage for the
        ticked model, which had no part in it."""
        model, points = quick_pentode("EL84")
        one_level = [{key: value for key, value in p.items() if key != "ug2"}
                     for p in points if p["ug2"] == max(q["ug2"] for q in points)]
        engine = AmplifierEngine()
        engine.set_data(
            [dict(p, series_id=sid) for sid in (0, TUBE_B_SID) for p in one_level],
            series_models={1: model}, series_model_parents={1: 0})
        params = _pair(sources=[MODEL_TYPE_KOREN], pp_raa=8.0)
        analysed = engine.analyze(params)
        assert analysed.error is None and analysed.pp_dist is not None
        drawn = engine.compute_working_line(params)
        assert drawn.error is None
        assert drawn.polyline and drawn.polyline == analysed.working_line.polyline
        assert (drawn.q_ua, drawn.q_ia) == (
            analysed.working_line.q_ua, analysed.working_line.q_ia)

    def test_without_its_second_tube_the_line_asks_for_it(self, triode) -> None:
        model, points = triode
        engine = _engine(points, model)
        view = engine.compute_working_line(_pair(pp_tube_b_sid=None))
        assert view.error == ENGINE_ERR_PP_NO_TUBE_B and view.polyline == []
        assert engine.analyze(_pair(pp_tube_b_sid=None)).error == ENGINE_ERR_PP_NO_TUBE_B

    def test_and_does_so_before_it_asks_for_a_screen(self) -> None:
        """On the points of a model that carry no screen voltage: the panel
        wanted the second tube, the line a voltage of the screen."""
        model, points = quick_pentode("EL84")
        engine = AmplifierEngine()
        engine.set_data(
            [{key: value for key, value in dict(p, series_id=1).items() if key != "ug2"}
             for p in points], is_triode=False,
            series_models={1: model}, series_model_parents={1: 0})
        alone = _pair(series_id=1, pp_tube_b_sid=None)
        assert engine.analyze(alone).error == ENGINE_ERR_PP_NO_TUBE_B
        assert engine.compute_working_line(alone).error == ENGINE_ERR_PP_NO_TUBE_B

    def test_two_tubes_without_a_model_ticked_say_nothing_of_one(
            self, triode) -> None:
        model, points = triode
        result = _engine(points, model).analyze(
            _pair(sources=[SOURCE_MEASUREMENTS]))
        assert WARN_PP_ON_CURVES_OF_TWO not in _codes(result)

    def test_dft_of_two_tubes_names_the_pair_not_the_model(
            self, triode) -> None:
        model, points = triode
        codes = _codes(_engine(points, model).analyze(
            _pair(hd_method=HD_METHOD_DFT)))
        assert WARN_DFT_PAIR_OF_TWO in codes
        assert WARN_DFT_NO_MODEL not in codes

    def test_dft_of_one_tube_without_a_model_names_the_model(
            self, triode) -> None:
        _model, points = triode
        codes = _codes(_engine(points, None, b_factor=None).analyze(
            _pair(two_tubes=False, hd_method=HD_METHOD_DFT,
                  sources=[SOURCE_MEASUREMENTS])))
        assert WARN_DFT_NO_MODEL in codes
        assert WARN_DFT_PAIR_OF_TWO not in codes

    @pytest.mark.parametrize("two_tubes, code, other", [
        (True, WARN_PP_ANODE_BEYOND_SCAN_OF_TWO, WARN_PP_ANODE_BEYOND_SCAN),
        (False, WARN_PP_ANODE_BEYOND_SCAN, WARN_PP_ANODE_BEYOND_SCAN_OF_TWO)])
    def test_the_advice_past_the_curves_fits_the_pair(
            self, triode, two_tubes: bool, code: str, other: str) -> None:
        """A model does not compute a pair of two tubes: the advice for
        them is a scan of both to a higher anode voltage."""
        _model, points = triode
        short = [p for p in points if p["ua"] <= SHORT_SCAN_UA]
        engine = _engine(short, None,
                         b_factor=B_HOTTER if two_tubes else None)
        codes = _codes(engine.analyze(_pair(
            two_tubes=two_tubes, half_swing=2 * SWING,
            sources=[SOURCE_MEASUREMENTS])))
        assert code in codes
        assert other not in codes


class TestAPairThatRestsBeyondItsScan:
    """Each tube rests at the supply voltage, less the drop of its half of
    the winding. With curves that end before it the panel told 0.36 W of
    2.24 W, in green, and not a word of it: of the single tube it was said."""

    ENDS_AT_V = 250.0

    def _told(self, result: object) -> List[Dict]:
        return [w for source in result.per_source.values()
                for w in source.warnings
                if w["code"] in (WARN_REST_BEYOND_SCAN,
                                 WARN_REST_BEYOND_SCAN_OF_TWO)]

    def _run(self, points: List[Dict], second: Optional[List[Dict]] = None,
             model: Optional[object] = None, **more: object) -> object:
        engine = AmplifierEngine()
        data = ([dict(p, series_id=0) for p in points]
                + [dict(p, series_id=TUBE_B_SID) for p in second or ()])
        engine.set_data(data, series_labels={}, srk=None, is_triode=True,
                        series_models=None if model is None else {0: model})
        return engine.analyze(_pair(two_tubes=second is not None, **{
            "ub": 300.0, "ug1_bias": -12.0,
            "sources": [SOURCE_MEASUREMENTS], **more}))

    def _short(self, points: List[Dict]) -> List[Dict]:
        assert max(p["ua"] for p in points) == 300.0
        return [p for p in points if p["ua"] <= self.ENDS_AT_V]

    @pytest.mark.parametrize("method", (
        HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV))
    def test_one_tube_says_where_it_rests_and_how_far_out(
            self, triode, method: str) -> None:
        _model, points = triode
        drop_kohm = 2.0
        result = self._run(self._short(points), hd_method=method,
                           pp_ra_dc=drop_kohm)
        rest_ua = 300.0 - result.pp_dist["iq_per_tube"] * drop_kohm
        assert self.ENDS_AT_V + 10.0 < rest_ua < 295.0
        assert self._told(result) == [{
            "code": WARN_REST_BEYOND_SCAN, "ua": f"{rest_ua:.0f}",
            "volts": f"{rest_ua - self.ENDS_AT_V:.0f}"}]
        assert self._told(self._run(points, hd_method=method)) == []

    def test_of_two_the_one_farther_out_is_told(self, triode) -> None:
        _model, points = triode
        short = self._short(points)
        for first, second in ((points, short), (short, points)):
            (told,) = self._told(self._run(first, second, pp_ra_dc=0.0))
            assert told == {"code": WARN_REST_BEYOND_SCAN_OF_TWO,
                            "volts": "50"}
        assert self._told(self._run(points, points, pp_ra_dc=0.0)) == []

    @pytest.mark.parametrize("past, count", ((2.0, 0), (3.0, 1)))
    def test_two_volts_are_the_last_reading(
            self, triode, past: float, count: int) -> None:
        _model, points = triode
        near = [p for p in points if p["ua"] <= 300.0]
        result = self._run(near, ub=300.0 + past, pp_ra_dc=0.0)
        assert len(self._told(result)) == count

    def test_a_pair_on_its_model_reads_no_curves(self, triode) -> None:
        model, points = triode
        result = self._run(self._short(points), model=model,
                           sources=[SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN],
                           hd_method=HD_METHOD_DFT)
        assert result.pp_source == MODEL_TYPE_KOREN
        assert self._told(result) == []

class TestBothTubesAtRest:

    @pytest.mark.parametrize("method", [HD_METHOD_5POINT,
                                        HD_METHOD_CHEBYSHEV])
    def test_the_figures_carry_the_rest_current_of_tube_b(
            self, triode, method: str) -> None:
        model, points = triode
        dist = _engine(points, model).analyze(_pair(hd_method=method)).pp_dist
        iq_a, iq_b = dist["iq_per_tube"], dist[KEY_IQ_TUBE_B]
        # each of its own curves; B drops a little more on the winding
        assert iq_a > 1.0
        assert iq_b == pytest.approx(B_HOTTER * iq_a, rel=0.02)
        assert iq_b < B_HOTTER * iq_a

    def test_one_tube_has_no_tube_b(self, triode) -> None:
        model, points = triode
        dist = _engine(points, model, b_factor=None).analyze(
            _pair(two_tubes=False, sources=[SOURCE_MEASUREMENTS])).pp_dist
        assert dist[KEY_IQ_TUBE_B] is None


class TestTheMeanCurrentsUnderTheSignal:
    """What a meter in the lead of an anode shows while the pair works - and
    the check in LTspice sets beside what it simulated."""

    @pytest.mark.parametrize("two_tubes, how", [
        (False, dict(hd_method=HD_METHOD_5POINT, sources=[SOURCE_MEASUREMENTS])),
        (False, dict(hd_method=HD_METHOD_CHEBYSHEV, sources=[SOURCE_MEASUREMENTS])),
        (False, dict(hd_method=HD_METHOD_DFT)),
        # (on the model: the measured curves have no such winding)
        (False, dict(hd_method=HD_METHOD_CHEBYSHEV, cathode_winding=0.1)),
        (True, dict(hd_method=HD_METHOD_5POINT)),
        (True, dict(hd_method=HD_METHOD_CHEBYSHEV)),
    ])
    def test_they_bring_what_the_tubes_and_the_load_take(
            self, triode, two_tubes: bool, how: Dict[str, object]) -> None:
        """In class AB the tubes draw more than at rest: with the currents of
        rest the supply would give a tenth less than goes out."""
        model, points = triode
        dist = _engine(points, model, B_HOTTER if two_tubes else None).analyze(
            _pair(two_tubes, ug1_bias=-10.0, half_swing=9.0, pp_ra_dc=0.0, **how)).pp_dist
        ia_b, pa_b = dist["ia_mean"], dist["pa_avg_mw"]
        if two_tubes:
            ia_b, pa_b = dist[KEY_IA_MEAN_TUBE_B], dist[KEY_PA_AVG_TUBE_B]
            assert ia_b > 1.05 * dist["ia_mean"]
        assert dist["ia_mean"] > 1.03 * dist["iq_per_tube"]
        out = dist["pa_avg_mw"] + pa_b + dist.get("pout_fund_mw", dist["pout_mw"])
        assert UB * (dist["ia_mean"] + ia_b) == pytest.approx(out, rel=0.004)


class TestThePanelOfThePair:
    """The panel of the amplifier tab shows the lines of both tubes."""

    @staticmethod
    def _html(result: object) -> str:
        from app.amp_results_text import pair_html
        return pair_html(result, result.params)

    def test_two_tubes(self, triode) -> None:
        model, points = triode
        result = _engine(points, model).analyze(_pair(ug1_bias=-12.0, half_swing=11.0))
        html = self._html(result)
        iq_b = result.pp_dist[KEY_IQ_TUBE_B]
        pa_b = (UB - iq_b * RA_DC) * iq_b / 1000.0
        # in class AB a tube is hotter at work than at rest
        signal_b = result.pp_dist[KEY_PA_AVG_TUBE_B] / 1000.0
        assert 1.05 * pa_b < signal_b < 2.0 * pa_b
        assert t("amp.pp_pa_b_signal_line", pa=f"{pa_b:.2f}", avg=f"{signal_b:.2f}",
                 max_pa=f"{NO_PA_LIMIT_W:.4g}") in html
        assert t("amp.pp_tube_b_ia_line", iq=f"{iq_b:.1f}", diff=(
            f"{result.pp_dist['iq_per_tube'] - iq_b:+.1f}")) in html
        assert t("amp.pp_source_line", source=t(
            "amp.source_measurements")) in html

    def test_one_tube(self, triode) -> None:
        model, points = triode
        result = _engine(points, model, b_factor=None).analyze(
            _pair(two_tubes=False, sources=[SOURCE_MEASUREMENTS]))
        html = self._html(result)
        line_b = t("amp.pp_pa_b_signal_line", pa="\x00", avg="\x00", max_pa="\x00")
        assert line_b.split("\x00")[0] not in html


class TestThePanelSaysBoth:

    DIST = {"iq_per_tube": 35.5, "i_min_per_tube": 10.0,
            KEY_IQ_TUBE_B: 45.1}
    UNDER_SIGNAL = {"pa_avg_mw": 8000.0, KEY_PA_AVG_TUBE_B: 12500.0}

    def test_the_rest_currents_and_their_difference(self) -> None:
        parts: List[str] = []
        parts.extend(swing_lines(dict(self.DIST), pair=True))
        assert t("amp.pp_tube_a_ia_line", iq="35.5", imin="10.0") in parts
        assert t("amp.pp_tube_b_ia_line", iq="45.1", diff="-9.6") in parts

    def test_one_tube_says_tube_current_as_before(self) -> None:
        parts: List[str] = []
        dist = dict(self.DIST, **{KEY_IQ_TUBE_B: None})
        parts.extend(swing_lines(dist, pair=True))
        assert t("amp.pp_tube_ia_line", iq="35.5", imin="10.0") in parts
        # the text of the line of B up to its first figure
        line_b = t("amp.pp_tube_b_ia_line", iq="\x00", diff="\x00")
        assert not any(part.startswith(line_b.split("\x00")[0])
                       for part in parts)

    def test_the_dissipation_of_both(self) -> None:
        dist = {**self.DIST, **self.UNDER_SIGNAL}
        a_line = pair_dissipation_line(dist, UB, RA_DC, PA_MAX_W)
        b_line = tube_b_dissipation_line(dist, UB, RA_DC, PA_MAX_W)
        pa_b = (UB - 45.1 * RA_DC) * 45.1 / 1000.0
        pa_a = (UB - 35.5 * RA_DC) * 35.5 / 1000.0
        assert t("amp.pp_pa_a_signal_line", pa=f"{pa_a:.2f}", avg="8.00",
                 max_pa=f"{PA_MAX_W:.4g}") in a_line
        assert t("amp.pp_pa_b_signal_line", pa=f"{pa_b:.2f}", avg="12.50",
                 max_pa=f"{PA_MAX_W:.4g}") in b_line

    @pytest.mark.parametrize("tube_a, tube_b, shown", [
        # B draws less, and has less to spare
        ((4000.0, None, 8.0), (1800.0, None, 2.0), "b"),
        ((1900.0, None, 2.0), (4000.0, None, 8.0), "a"),
        # ... under the signal: at rest it is A that is nearer its limit
        ((1500.0, 1600.0, 2.0), (3000.0, 7900.0, 8.0), "b"),
        # one of a card without a limit: by what they take
        ((1800.0, None, 2.0), (1900.0, None, 0.0), "b"),
        ((None, None, 2.0), (1900.0, None, 0.0), "b")])
    def test_the_screen_is_that_of_the_tube_with_the_least_to_spare(
            self, tube_a: Tuple, tube_b: Tuple, shown: str) -> None:
        """Each against its own card: the hotter one stood against that of A."""
        line = pair_screen_line(tube_a, tube_b)
        rest_mw, signal_mw, limit_w = tube_a if shown == "a" else tube_b
        assert line == t("amp.pp_screen_line") + screen_dissipation_text(rest_mw, limit_w, signal_mw)

    def test_each_is_held_to_its_own_card(self, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        """An EL84 beside an EL34 was shown against the 25 W of that one."""
        window._on_compare_show_main_plot(
            [dict(point, series_id=sid, lamp_type=tube, lamp_id="x")
             for sid, tube in ((1, "EL34"), (2, "EL84")) for point in quick_pentode("EL84")[1]],
            {1: "one", 2: "two"}, {}, {1: False, 2: False})
        panel = window.amp_control_panel
        for combo, chosen in ((panel.circuit_combo, CIRCUIT_PP), (panel.source_combo, 1), (panel.pp_tube_b_combo, 2)):
            combo.setCurrentIndex(combo.findData(chosen))
        panel.pp_matched_check.setChecked(False)
        panel.ub_spin.setValue(UB)
        panel.ug1_spin.setValue(-7.3)
        first, second = (find_lamp(window.lamps, tube) for tube in ("EL34", "EL84"))
        given: Dict[str, Tuple] = {}
        monkeypatch.setattr(amp_results_text, "tube_b_dissipation_line",
                            lambda _dist, _ub, _ra, limit: given.setdefault("anode", limit) and None)
        monkeypatch.setattr(amp_results_text, "pair_screen_line", lambda *tubes: given.setdefault(
            "screen", tuple(limit for _rest, _signal, limit in tubes)) and None)
        window.amplifier.update()
        assert given == {"anode": second.pa_max, "screen": (first.pig2_max, second.pig2_max)}
        assert first.pa_max != second.pa_max and first.pig2_max != second.pig2_max
        # ... and so is every pair the tools offer
        asked = calls_of(monkeypatch, type(window.amp_engine), "bias_of_least_distortion")
        window.amplifier.auto_q()
        assert (asked[0]["params"].pa_max_b, asked[0]["params"].pg2_max_b) == (second.pa_max, second.pig2_max)
        worker = MagicMock()
        monkeypatch.setattr(optimize_worker, "OptimizeWorker", worker)
        window.amplifier.optimizer.run()
        limits = worker.call_args.kwargs["constraints"]
        assert limits.pa_limits_mw() == (1000.0 * first.pa_max, 1000.0 * second.pa_max)
        assert limits.pg2_limits_mw() == (1000.0 * first.pig2_max, 1000.0 * second.pig2_max)
        # (one supply for both anodes: the lower of the two)
        assert limits.ua_max_v == second.ua_max_limit < first.ua_max_limit
        # two of the first tube go by its card alone, whatever the list of the
        # second is left at, and whatever tube the current scan is of
        panel.pp_matched_check.setChecked(True)
        assert panel.pp_tube_b_combo.currentData() == 2
        type_of = window.plot_mgr.series_tube_type
        monkeypatch.setattr(window.plot_mgr, "series_tube_type", lambda sid: type_of(sid) if sid else "EL84")
        alone = window.amplifier.stage.as_analysed()
        assert (alone.pa_max_b, alone.pg2_max_b) == (0.0, 0.0)

    def test_one_tube_has_no_line_of_b(self) -> None:
        dist = dict(self.DIST, **{KEY_IQ_TUBE_B: None})
        assert tube_b_dissipation_line(dist, UB, RA_DC, PA_MAX_W) is None
        assert t("amp.pp_pa_rest_line", pa=f"{(UB - 35.5 * RA_DC) * 35.5 / 1000.0:.2f}",
                 max_pa=f"{PA_MAX_W:.4g}") in pair_dissipation_line(
                     dist, UB, RA_DC, PA_MAX_W)
