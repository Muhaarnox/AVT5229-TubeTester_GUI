"""A single tube read by 5-point whose bias and swing ends stand on three
measured levels with none between: the ordinates at half the swing lie on
the chords, and the third harmonic comes out zero whatever the tube. That
zero is no reading — the third harmonic is not read (a dash, with the
reason), and THD is the second harmonic alone, said to be so. The second
harmonic is a reading (the bend across the three levels) and stays.

A pair in the same place gives no figures at all (it cancels the second
harmonic too) — tests/test_pair_without_a_level_inside_the_swing.py.
"""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Dict, List

import pytest

import pyqtgraph as pg

import app.amp_plots as amp_plots
import app.amplifier_tab as amplifier_tab
from app.amp_results_text import sources_beside_html
from app.amplifier_report import format_source_results
from app.report import ReportStage, build_report_lines
from app.stage_text import hd2_alone_mark, sweep_edge_mark
from app.working_line import WorkingLineController
from i18n_setup import available_locales, t, translator_for
from lm19.amp_engine import (
    AmplifierEngine, AmpParams, WARN_HD3_NOT_READ, WorkingLineView,
)
from lm19.amplifier import (
    ResistiveLoadLine, compute_distortion, compute_distortion_model,
    find_intersections, find_intersections_model, sweep_amplitude,
)
from lm19.amplifier.distortion import compute_closed_loop_curves
from lm19.amplifier.constants import (
    CIRCUIT_SE, HD_METHOD_5POINT, KEY_HD3_NOT_READ, KEY_HD3_NOT_READ_OPEN,
)
from lm19.constants import GRID_LEVEL_SPREAD_V, SOURCE_MEASUREMENTS
from lm19.label_formats import NO_VALUE

pytestmark = pytest.mark.usefixtures("qapp")


# ── module local constants ──
# a three-halves-power triode: Ia = K (Ug1 + Ua/mu)^1.5 (mA, V)
K_MA = 0.3
MU = 8.0
UB = 250.0
RA_KOHM = 10.0
UA_STEP_V = 10.0
UA_TOP_V = 400.0
LOWEST = -32.0
HIGHEST = 0.0
STEP = 2.0                     # the levels stand 2 V apart
BIAS = -20.0                   # on a level
# a curved tube has a second harmonic across three levels (0.78 % here)
CURVED_HD2_FLOOR_PCT = 0.1
# swings of the amplitude sweep half a level apart: one of them ends on
# the levels next to the bias
SWEEP_STEPS = 24
LOCALES_DIR = Path(__file__).resolve().parents[1] / "locales"
EN = translator_for("en")
# the name a second source of the same figures is drawn under
SECOND_SOURCE = "koren"
# the gain a loop on the curves is set against
LOOP_GAIN = 20.0
# a hand-built characteristic around a bias at zero
REST_MA = 20.0
SLOPE = 5.0
BEND = 0.4                     # the second-order part
CUBE = 0.2                     # the third-order part
NUDGE = 1e-6


def _ia(ua: float, ug1: float) -> float:
    return K_MA * max(0.0, ug1 + ua / MU) ** 1.5


def _levels(step: float = STEP) -> List[float]:
    count = int(round((HIGHEST - LOWEST) / step))
    return [LOWEST + step * i for i in range(count + 1)]


def _points(step: float = STEP) -> List[Dict]:
    ua_count = int(UA_TOP_V / UA_STEP_V)
    return [{"ua": UA_STEP_V * (i + 1), "ug1": g,
             "ia": _ia(UA_STEP_V * (i + 1), g), "series_id": 0}
            for g in _levels(step) for i in range(ua_count)]


def _line() -> ResistiveLoadLine:
    return ResistiveLoadLine(ub=UB, ra=RA_KOHM)


def _crossings() -> List[Dict]:
    return find_intersections(_points(), _line())


def _characteristic(x: float) -> float:
    return REST_MA + SLOPE * x + BEND * x ** 2 + CUBE * x ** 3


def _hand_crossings(drives: List[float]) -> List[Dict]:
    """Crossings of a resistive line at ``drives`` (bias at zero) of the
    characteristic above."""
    return [{"ug1": x, "ia": _characteristic(x),
             "ua": UB - RA_KOHM * _characteristic(x)} for x in drives]


def _flagged() -> Dict:
    dist = compute_distortion(_crossings(), ug1_bias=BIAS, half_swing=STEP)
    assert dist is not None and dist[KEY_HD3_NOT_READ]
    return dist


class TestTheReading:

    def test_three_levels_read_no_third_harmonic(self) -> None:
        dist = _flagged()
        assert dist["hd3"] is None
        assert dist["thd"] == pytest.approx(dist["hd2"])
        # the bend across the three levels is read: a curved tube has it
        assert dist["hd2"] > CURVED_HD2_FLOOR_PCT

    def test_the_second_harmonic_is_the_bend_across_the_three(self) -> None:
        crossings = sorted(_crossings(), key=lambda p: p["ug1"])
        at = {round(p["ug1"], 6): p["ia"] for p in crossings}
        low, rest, high = at[BIAS - STEP], at[BIAS], at[BIAS + STEP]
        half = ((high + rest) / 2.0) - ((rest + low) / 2.0)
        b1 = ((high - low) + half) / 3.0
        b2 = (high + low - 2.0 * rest) / 4.0
        assert _flagged()["hd2"] == pytest.approx(abs(b2 / b1) * 100.0,
                                                 rel=1e-9)

    def test_a_level_between_is_read(self) -> None:
        dist = compute_distortion(_crossings(), ug1_bias=BIAS,
                                  half_swing=2.0 * STEP)
        assert dist is not None
        assert dist[KEY_HD3_NOT_READ] is False
        assert dist["hd3"] > 0.0
        assert dist["thd"] == pytest.approx(math.hypot(dist["hd2"],
                                                       dist["hd3"]))

    def test_the_model_reads_its_own_ordinates(self) -> None:
        """Ordinates read off a model at their own drive voltages: the
        sparse levels set the window only."""

        class _Tube:
            def ia(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
                return _ia(ua, ug1)

        crossings = find_intersections_model(_Tube(), _line(), _levels())
        dist = compute_distortion_model(_Tube(), _line(), crossings,
                                        ug1_bias=BIAS, half_swing=STEP)
        assert dist is not None
        assert dist[KEY_HD3_NOT_READ] is False
        assert dist["hd3"] > 0.0


class TestWhereALevelStandsBetween:
    """Bias at zero, swing 2: the levels at the bias and the ends, and the
    spare ones beyond the swing on both sides."""

    HALF = 2.0
    ENDS = [-4.0, -2.0, 0.0, 2.0, 4.0]

    def _read(self, extra: List[float]) -> bool:
        dist = compute_distortion(_hand_crossings(self.ENDS + extra),
                                  ug1_bias=0.0, half_swing=self.HALF)
        assert dist is not None
        return not dist[KEY_HD3_NOT_READ]

    def test_bias_and_ends_alone_are_not_read(self) -> None:
        assert self._read([]) is False

    @pytest.mark.parametrize("side", [1.0, -1.0])
    def test_at_the_spread_from_the_bias_it_is_the_bias(self,
                                                        side: float) -> None:
        assert self._read([side * GRID_LEVEL_SPREAD_V]) is False
        assert self._read([side * (GRID_LEVEL_SPREAD_V + NUDGE)]) is True

    @pytest.mark.parametrize("side", [1.0, -1.0])
    def test_at_the_spread_from_an_end_it_is_the_end(self,
                                                     side: float) -> None:
        assert self._read([side * (self.HALF - GRID_LEVEL_SPREAD_V)]) is False
        assert self._read(
            [side * (self.HALF - GRID_LEVEL_SPREAD_V - NUDGE)]) is True

    @pytest.mark.parametrize("side", [1.0, -1.0])
    def test_one_side_holding_a_level_is_read(self, side: float) -> None:
        assert self._read([side * self.HALF / 2.0]) is True


def _engine_result(half_swing: float):
    engine = AmplifierEngine()
    engine.set_data(_points(), series_labels={}, srk=None, is_triode=True,
                    series_models=None)
    params = AmpParams(circuit=CIRCUIT_SE, ub=UB, ra=RA_KOHM, ug1_bias=BIAS,
                       half_swing=half_swing, hd_method=HD_METHOD_5POINT,
                       series_id=0, sources=[SOURCE_MEASUREMENTS],
                       pa_max=1000.0)
    return engine.analyze(params).per_source[SOURCE_MEASUREMENTS]


def _swept(half_swing: float = STEP):
    """The analysis with its sweeps. At a swing of one level step the
    swing sweep reads no third harmonic at that one swing, the load sweep
    at none of its loads; at two steps the load sweep reads it at all."""
    engine = AmplifierEngine()
    engine.set_data(_points(), series_labels={}, srk=None, is_triode=True,
                    series_models=None)
    return engine.analyze(AmpParams(
        circuit=CIRCUIT_SE, ub=UB, ra=RA_KOHM, ug1_bias=BIAS,
        half_swing=half_swing, hd_method=HD_METHOD_5POINT, series_id=0,
        sources=[SOURCE_MEASUREMENTS], pa_max=1000.0,
        amp_steps=SWEEP_STEPS))


class TestTheEngineSaysIt:

    def test_the_warning_is_given_once(self) -> None:
        sr = _engine_result(STEP)
        assert sr.dist["hd3"] is None
        assert [w["code"] for w in sr.warnings].count(WARN_HD3_NOT_READ) == 1

    def test_no_warning_where_it_is_read(self) -> None:
        sr = _engine_result(2.0 * STEP)
        assert sr.dist["hd3"] is not None
        assert all(w["code"] != WARN_HD3_NOT_READ for w in sr.warnings)


class TestThePanelSaysIt:

    def test_a_dash_the_mark_and_the_reason(self) -> None:
        """A dash without the unit of a figure; the mark after the unit
        of the THD."""
        sr = _engine_result(STEP)
        html = format_source_results(sr, 1000.0)
        assert f"HD3={NO_VALUE} " in html
        assert f"HD3={NO_VALUE}%" not in html
        assert (f"THD={sr.dist['thd']:.2f}%"
                + t("amp.thd_hd2_only")) in html
        assert t("amp.warn_hd3_not_read") in html

    def test_none_of_it_where_it_is_read(self) -> None:
        sr = _engine_result(2.0 * STEP)
        html = format_source_results(sr, 1000.0)
        assert f"HD3={sr.dist['hd3']:.2f}%" in html
        assert t("amp.thd_hd2_only") not in html
        assert t("amp.warn_hd3_not_read") not in html


class TestTheLineSaysIt:

    def _text(self, hd: Dict) -> str:
        controller = WorkingLineController.__new__(WorkingLineController)
        return controller._info_text(WorkingLineView(
            circuit=CIRCUIT_SE, hd=hd, method_used=HD_METHOD_5POINT))

    def test_a_dash_and_the_mark(self) -> None:
        hd = _flagged()
        text = self._text(hd)
        assert t("plot.Wl_hd_line",
                 thd=f"{hd['thd']:.2f}",
                 hd2_only=t("amp.thd_hd2_only"),
                 hd2=f"{hd['hd2']:.2f}", hd3=NO_VALUE,
                 method=t("plot.Wl_method_5point")) in text
        assert f"{hd['thd']:.2f}%{t('amp.thd_hd2_only')}" in text
        assert f"HD3 {NO_VALUE})" in text

    def test_a_reading_where_it_is_read(self) -> None:
        hd = compute_distortion(_crossings(), ug1_bias=BIAS,
                                half_swing=2.0 * STEP)
        text = self._text(hd)
        assert f"HD3 {hd['hd3']:.2f}%" in text
        assert t("amp.thd_hd2_only") not in text


class TestTheReportSaysIt:

    def _lines(self, figures: Dict) -> List:
        params = AmpParams(circuit=CIRCUIT_SE, ub=UB, ra=RA_KOHM,
                           ug1_bias=BIAS, half_swing=STEP)
        stage = ReportStage(params=params,
                            figures=dict(figures, method=HD_METHOD_5POINT))
        return build_report_lines("6N1P", "P1", stage=stage, tr=EN)

    def test_a_dash_the_mark_and_the_reason(self) -> None:
        lines = self._lines(_flagged())
        text = "\n".join(line for _role, line in lines)
        assert f"HD3 {NO_VALUE}" in text
        assert EN("amp.thd_hd2_only") in text
        assert ("body", "⚠ " + EN("amp.warn_hd3_not_read")) in lines
        assert EN("report.Distortion_failed", reason="x").split("x")[0] \
            not in text

    def test_none_of_it_where_it_is_read(self) -> None:
        lines = self._lines(compute_distortion(
            _crossings(), ug1_bias=BIAS, half_swing=2.0 * STEP))
        text = "\n".join(line for _role, line in lines)
        assert EN("amp.thd_hd2_only") not in text
        assert ("body", "⚠ " + EN("amp.warn_hd3_not_read")) not in lines


class TestTheSweepsSayIt:

    def test_rows_with_no_level_between_have_no_third_harmonic(self) -> None:
        rows = sweep_amplitude(_points(), _line(), BIAS, steps=SWEEP_STEPS)
        unread = [r for r in rows if r["hd3"] is None]
        read = [r for r in rows if r["hd3"] is not None]
        assert unread and read
        for row in unread:
            assert row["thd"] == pytest.approx(row["hd2"])
        assert max(r["half_swing"] for r in unread) < min(
            r["half_swing"] for r in read)

    def test_a_gap_in_the_curve_not_a_zero(self) -> None:
        values = amp_plots._unread_as_gap([1.0, None, 2.0])
        assert values[0] == 1.0 and values[2] == 2.0
        assert math.isnan(values[1])

    def test_the_readout_says_a_dash_and_the_mark(self) -> None:
        text = amp_plots._harmonics_readout(_flagged())
        assert f"HD3={NO_VALUE}" in text
        assert t("amp.thd_hd2_only") in text

    def test_an_interpolated_readout_with_one_side_unread(self) -> None:
        """Between a row that reads HD3 and one that does not, the readout
        has no HD3 to interpolate: a dash, and THD marked."""
        row = {"thd": 2.0, "hd2": 2.0, KEY_HD3_NOT_READ: 0.5}
        text = amp_plots._harmonics_readout(row)
        assert f"HD3={NO_VALUE}" in text
        assert t("amp.thd_hd2_only") in text

    @pytest.mark.parametrize("several", [False, True])
    def test_the_tab_draws_the_gaps(self, several: bool) -> None:
        """Both sweep plots of the tab, with one source and with several:
        the HD3 curve has a gap where a row read none — the swing that
        ends on the levels next to the bias, and every load at a swing of
        one level step."""
        result = _swept()
        if several:
            # the same sweeps under a second source: the plots draw a
            # curve per source in the colour of its source
            result.per_source[SECOND_SOURCE] = result.per_source[
                SOURCE_MEASUREMENTS]
        tab = amplifier_tab.AmplifierTab()
        try:
            tab.render(result)
            for plot in (tab.thd_pout_plot, tab.hd_ra_plot):
                curves = [item for item in plot.listDataItems()
                          if (item.name() or "").startswith(("HD3", t(
                              "amp.legend_hd3")))]
                assert len(curves) == (2 if several else 1)
                for hd3 in curves:
                    assert any(math.isnan(y) for y in hd3.yData)
                    assert hd3.opts.get("connect") == "finite"
        finally:
            tab.deleteLater()

    @pytest.mark.parametrize("half_swing, marked", [(STEP, True),
                                                     (2.0 * STEP, False)])
    def test_the_least_thd_of_the_load_plot_is_marked(
            self, half_swing: float, marked: bool) -> None:
        """The note at the least THD of the load plot marks a THD that is
        the second harmonic alone, and only such a THD."""
        tab = amplifier_tab.AmplifierTab()
        try:
            tab.render(_swept(half_swing))
            notes = [item.textItem.toPlainText()
                     for item in tab.hd_ra_plot.getPlotItem().items
                     if isinstance(item, pg.TextItem)]
            least = [note for note in notes if note.startswith("min THD")]
            assert len(least) == 1
            assert (t("amp.thd_hd2_only") in least[0]) is marked
        finally:
            tab.deleteLater()

    def test_the_readout_over_the_rows_says_it(self) -> None:
        """The crosshair readout of both sweep plots, over the rows the
        engine gave: next to a row that read no third harmonic, a dash
        and the THD marked; between two rows that read it, a figure and
        no mark. The rows carry what their THD is made of."""
        tab = amplifier_tab.AmplifierTab()
        try:
            tab.render(_swept())
            sweeps = (
                (tab.thd_pout_plot.rows, "half_swing", tab.thd_pout_plot.row_at,
                 tab.thd_pout_plot.readout_text, True),
                (tab.hd_ra_plot.rows, "ra", tab.hd_ra_plot.row_at,
                 tab.hd_ra_plot.readout_text, False))
            for rows, axis, interpolate, readout, has_read in sweeps:
                flagged = [bool(row.get(KEY_HD3_NOT_READ)) for row in rows]
                assert any(flagged)
                assert any(not f for f in flagged) == has_read
                for j in range(len(rows) - 1):
                    middle = 0.5 * (rows[j][axis] + rows[j + 1][axis])
                    text = readout(middle, interpolate(middle))
                    if flagged[j] or flagged[j + 1]:
                        assert f"HD3={NO_VALUE}" in text
                        assert t("amp.thd_hd2_only") in text
                    else:
                        assert f"HD3={NO_VALUE}" not in text
                        assert t("amp.thd_hd2_only") not in text
                # right on a row: that row, whatever stands beside it
                for row, unread in zip(rows, flagged):
                    text = readout(row[axis], interpolate(row[axis]))
                    assert (f"HD3={NO_VALUE}" in text) is unread
                    assert (t("amp.thd_hd2_only") in text) is unread
        finally:
            tab.deleteLater()


class TestTheComparisonOfSourcesSaysIt:
    """The table of the sources side by side (panel and amplifier
    report): a THD of the second harmonic alone is marked, and against a
    whole one it has no difference to show."""

    @staticmethod
    def _thd_row(first_unread: bool, second_unread: bool) -> List[str]:
        result = _swept(2.0 * STEP)
        read = result.per_source[SOURCE_MEASUREMENTS]
        assert not read.dist[KEY_HD3_NOT_READ]

        def source(unread: bool, scale: float) -> object:
            dist = dict(read.dist, thd=read.dist["thd"] * scale,
                        **{KEY_HD3_NOT_READ: unread})
            if unread:
                dist["hd3"] = None
            return dataclasses.replace(read, dist=dist)

        result.per_source = {
            SOURCE_MEASUREMENTS: source(first_unread, 1.0),
            SECOND_SOURCE: source(second_unread, 1.25)}
        html = sources_beside_html(result, result.params)
        row = html.split("<td><b>THD, %</b></td>", 1)[1].split("</tr>", 1)[0]
        return [cell.split("</td>", 1)[0]
                for cell in row.split("<td>")[1:]]

    def test_the_second_alone_against_a_whole_one(self) -> None:
        first, second, delta = self._thd_row(True, False)
        assert first.endswith(t("amp.thd_hd2_only"))
        assert t("amp.thd_hd2_only") not in second
        assert delta == "—"

    def test_a_whole_one_against_the_second_alone(self) -> None:
        first, second, delta = self._thd_row(False, True)
        assert t("amp.thd_hd2_only") not in first
        assert second.endswith(t("amp.thd_hd2_only"))
        assert delta == "—"

    @pytest.mark.parametrize("unread", [False, True])
    def test_like_against_like_has_its_difference(self,
                                                  unread: bool) -> None:
        first, second, delta = self._thd_row(unread, unread)
        assert delta == "+25.0%"
        assert (t("amp.thd_hd2_only") in first) is unread


class TestTheLoopSaysIt:

    def test_the_loop_thd_is_marked(self) -> None:
        from app.amplifier_report import feedback_lines
        from lm19.amp_engine import SourceResult
        from lm19.amplifier.constants import NFB_METHOD_CURVES
        sr = SourceResult()
        sr.nfb = {"nfb_db": 20.0, "gain_closed": 1.0, "gain_closed_db": 0.0,
                  "zout_closed": 0.1, "df_closed": 10.0}
        mark = t("amp.thd_hd2_only")
        loop = {"thd": 0.42, "thd_open": 3.0, "drive": 20.0,
                "depth_db": 20.0, "method": NFB_METHOD_CURVES,
                KEY_HD3_NOT_READ: True, KEY_HD3_NOT_READ_OPEN: False}
        sr.nfb_loop = loop
        marked = "\n".join(feedback_lines(sr))
        assert "0.42%" + mark in marked
        assert "3.00%" + mark not in marked
        # the figure without the loop by its own flag
        sr.nfb_loop = dict(loop, **{KEY_HD3_NOT_READ: False,
                                    KEY_HD3_NOT_READ_OPEN: True})
        marked = "\n".join(feedback_lines(sr))
        assert "3.00%" + mark in marked
        assert "0.42%" + mark not in marked
        sr.nfb_loop = dict(loop, **{KEY_HD3_NOT_READ: False})
        assert t("amp.thd_hd2_only") not in "\n".join(feedback_lines(sr))

    @pytest.mark.parametrize("swing, feedback_db, closed, without", [
        (STEP * 1.02, 6.0, False, True),
        (STEP * 1.02, 3.0, True, True),
        (STEP * 1.05, 6.0, False, False),
    ])
    def test_each_figure_of_a_loop_carries_its_own_flag(
            self, swing: float, feedback_db: float, closed: bool,
            without: bool) -> None:
        """A loop on the curves reads at its own drive: the figure with
        the loop and the one without it each say whether the third
        harmonic was read — a swing held to one step reads none without
        the loop, while the loop's wider drive may take in a level."""
        loop, why = compute_closed_loop_curves(
            _crossings(), BIAS, swing, feedback_db, gain=LOOP_GAIN,
            method=HD_METHOD_5POINT, ub=UB)
        assert loop is not None, why
        assert loop[KEY_HD3_NOT_READ] is closed
        assert loop[KEY_HD3_NOT_READ_OPEN] is without


def _templates(locale: str, placeholder: str) -> Dict[tuple, str]:
    data = json.loads((LOCALES_DIR / f"{locale}.json").read_text(
        encoding="utf-8"))
    return {(section, key): text
            for section, items in data.items() if isinstance(items, dict)
            for key, text in items.items()
            if isinstance(text, str) and placeholder in text}


# Templates printing a THD that need no mark: the settled figures of a
# screen resistor are read off a model, which reads its own third
# harmonic; a typical mode of the tube reference prints the distortion a
# datasheet states, which no reading of harmonics here produced; the least one a
# scan tells is a bound, the figure of no stage.
NO_MARK_NEEDED = {("amp", "screen_feed_settled_numbers"), ("tubes", "cmp_mode_thd"),
                  ("amp", "opt_point_thd_not_told")}


@pytest.mark.parametrize("locale", available_locales())
def test_the_mark_follows_the_unit_in_every_language(locale: str) -> None:
    """Every template that prints a THD carries the mark of the second
    harmonic alone right after the unit ("10.69% (HD2 only)", in each
    language with its own spacing before "%"), and HD3 carries its unit
    in its value — a dash has none."""
    thd = _templates(locale, "%{thd}")
    assert NO_MARK_NEEDED <= thd.keys()
    for where, text in thd.items():
        if where not in NO_MARK_NEEDED:
            assert "%%{hd2_only}" in text, (locale, where)
    for where, text in _templates(locale, "%{thd_open}").items():
        assert "%%{hd2_only_open}" in text, (locale, where)
    for where, text in _templates(locale, "%{hd3}").items():
        assert "%{hd3}%" not in text, (locale, where)


# marks set right after a figure: the gap before each is the translation's
AFTER_A_FIGURE = ("thd_hd2_only", "sweep_extreme_at_edge")
FULL_WIDTH_OPEN = chr(0xFF08)


@pytest.mark.parametrize("locale", available_locales())
@pytest.mark.parametrize("key", AFTER_A_FIGURE)
def test_a_mark_after_a_figure_brings_its_own_gap(locale: str,
                                                  key: str) -> None:
    """A mark in half-width brackets brings one space before it, a mark
    in full-width brackets none — and the code adds no gap of its own
    (it set a half-width space before a full-width bracket)."""
    text = json.loads((LOCALES_DIR / f"{locale}.json").read_text(
        encoding="utf-8"))["amp"][key]
    if text.lstrip().startswith(FULL_WIDTH_OPEN):
        assert not text[0].isspace(), locale
    else:
        assert text.startswith(" ") and not text[1].isspace(), locale
    say = translator_for(locale)
    assert hd2_alone_mark({KEY_HD3_NOT_READ: True}, say) == say(
        "amp.thd_hd2_only")
    row = {"ra": 1.0}
    assert sweep_edge_mark([row], row, "ra", say) == say(
        "amp.sweep_extreme_at_edge")
