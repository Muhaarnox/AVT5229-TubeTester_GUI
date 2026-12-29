"""Regression tests for ``AmplifierTab``.

Covers the plot-only widget: ``AmplifierTab`` renders an
``AnalysisResult``; controls live in ``AmpControlPanel`` and
computation in ``AmplifierEngine``.
"""

from types import SimpleNamespace

import pytest

from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QDoubleSpinBox

from app.amplifier_report import imd_line, method_label
from app.amplifier_tab import AmplifierTab
from i18n_setup import t
from lm19.label_formats import MINUS_SIGN, NO_VALUE
from lm19.amp_engine import (
    VIEW_ERR_NO_DATA, AmpParams, AnalysisResult, SourceResult,
    ENGINE_ERR_PP_NO_TUBE_B,
)
from lm19.amplifier import (
    ResistiveLoadLine,
    PushPullLoadLine,
)
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    CIRCUIT_SE,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_CHEBYSHEV_PP,
    LIMIT_CUTOFF,
    LIMIT_GRID_CURRENT,
    HD_METHOD_DFT,
    IMD_METHOD_CURVES,
    MIN_SWING_V,
)
from lm19.constants import MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS
from lm19.optimizer import OPT_ERR_NO_VALID_POINTS

pytestmark = [pytest.mark.smoke_ui, pytest.mark.usefixtures("qapp")]


@pytest.fixture
def tab():
    t = AmplifierTab()
    yield t
    t.close()


# ── Fake results ──────────────────────────────────────────────────

_FAKE_DIST = {
    "hd2": 2.8, "hd3": 1.5, "thd": 3.2, "pout_mw": 1250.0,
    "ug1_0": -7.25, "ua_0": 200.0, "ia_0": 10.0,
    "i_max": 14.0, "i_min": 6.0,
    "ua_max": 220.0, "ua_min": 180.0,
    "half_swing": 3.0,
    "manual_swing_clamped": False,
    "requested_half_swing": 3.0,
    "insufficient_signal": False,
    "amp_class": "A",
    "pdc_mw": 2500.0, "eta_pct": 50.0,
}

_FAKE_STAGE = {"gain": 20.0, "gain_db": 26.0, "zout": 4.5, "df": 1.1, "method": "numerical"}
# the shape compute_headroom returns: the limit of each side by itself
_FAKE_HEADROOM = {"max_swing": 4.5, "clip_neg": LIMIT_CUTOFF,
                  "clip_pos": LIMIT_GRID_CURRENT,
                  "swing_neg": 4.5, "swing_pos": 6.0}
_FAKE_IMD = {"imd2": 1.5, "imd3": 0.3, "imd_total": 1.53,
             "half_swing": 3.0, "levels": 5, "method": IMD_METHOD_CURVES}

_FAKE_SWEEP_AMP = [
    {"half_swing": 1.0, "hd2": 1.0, "hd3": 0.5, "thd": 1.1, "pout_mw": 100},
    {"half_swing": 2.0, "hd2": 2.0, "hd3": 0.8, "thd": 2.2, "pout_mw": 400},
    {"half_swing": 3.0, "hd2": 2.8, "hd3": 1.5, "thd": 3.2, "pout_mw": 1250},
]

_FAKE_SWEEP_RA = [
    {"ra": 3.0, "hd2": 3.5, "hd3": 1.0, "thd": 3.6, "pout_mw": 2000},
    {"ra": 5.0, "hd2": 2.8, "hd3": 1.5, "thd": 3.2, "pout_mw": 1250},
    {"ra": 8.0, "hd2": 2.0, "hd3": 1.8, "thd": 2.7, "pout_mw": 800},
]


def _make_se_result(**overrides) -> AnalysisResult:
    """Build a standard SE AnalysisResult."""
    sr = SourceResult(
        dist=dict(_FAKE_DIST),
        imd=dict(_FAKE_IMD),
        headroom=dict(_FAKE_HEADROOM),
        stage=dict(_FAKE_STAGE),
        sweep_amp=list(_FAKE_SWEEP_AMP),
        sweep_ra=list(_FAKE_SWEEP_RA),
        method_used=HD_METHOD_CHEBYSHEV,
    )
    r = AnalysisResult(
        per_source={"measurements": sr},
        load_line=ResistiveLoadLine(250.0, 5.0),
        circuit=CIRCUIT_SE,
        params=AmpParams(ub=250, ra=5, ug1_bias=-7.0, half_swing=3.0),
    )
    for k, v in overrides.items():
        setattr(r, k, v)
    return r


def _make_pp_result() -> AnalysisResult:
    sr = SourceResult(
        headroom=dict(_FAKE_HEADROOM),
        sweep_amp=list(_FAKE_SWEEP_AMP),
        method_used=HD_METHOD_5POINT,
    )
    return AnalysisResult(
        per_source={"measurements": sr},
        pp_dist={
            "hd2": 0.5, "hd3": 0.3, "thd": 0.58, "pout_mw": 5000.0,
            "balance_error": 1.2,
        },
        load_line=PushPullLoadLine(250.0, 8.0),
        circuit=CIRCUIT_PP,
        params=AmpParams(ub=250, ra=5, ug1_bias=-7.0, circuit=CIRCUIT_PP, pp_raa=8.0),
    )


# ═══════════════════════════════════════════════════════════════════
# 1. RENDER SE RESULTS
# ═══════════════════════════════════════════════════════════════════

class TestRenderSE:
    """Test render() for SE circuits."""

    def test_render_returns_html(self, tab):
        result = _make_se_result()
        html = tab.render(result)
        assert isinstance(html, str)
        assert len(html) > 0

    def test_render_contains_q_point(self, tab):
        html = tab.render(_make_se_result())
        assert t("amp.q_point_line", ua="200", ia="10.0", ug1=f"{MINUS_SIGN}7.25", cls="A") in html

    def test_render_contains_thd(self, tab):
        html = tab.render(_make_se_result())
        assert "THD=3.20%" in html

    def test_render_contains_headroom(self, tab):
        html = tab.render(_make_se_result())
        assert t("amp.headroom_short", swing="4.5") in html

    @pytest.mark.parametrize("factor, said", [
        (1.1, "1.1"), (0.053, "0.05"), (None, NO_VALUE)],
        ids=["above one", "a pentode", "no load to damp"])
    def test_render_contains_gain(self, tab, factor, said):
        result = _make_se_result()
        (source,) = result.per_source.values()
        source.stage["df"] = factor
        line = t("amp.gain_line", gain="20.0", gain_db="26.0", zout="4.5", df=said)
        assert line.split("<span")[0].rstrip() in tab.render(result)

    def test_render_contains_imd(self, tab):
        """The intermodulation line of the result, what it is included."""
        html = tab.render(_make_se_result())
        lines = imd_line(dict(_FAKE_IMD), None)
        assert lines and all(line in html for line in lines)

    def test_render_shows_hd_method_line(self, tab):
        """Result HTML must include 'HD method: <name>' line so user knows
        which method (5point/chebyshev/dft) generated the THD value."""
        html = tab.render(_make_se_result())
        assert "HD method" in html
        # _make_se_result has dist without 'method' key, so falls back to
        # SourceResult.method_used="chebyshev" — shown by its name
        assert t("amp.opt_method_used",
                 method=method_label(HD_METHOD_CHEBYSHEV)) in html

    def test_render_uses_dist_method_when_present(self, tab):
        """When dist['method'] is set (e.g. by compute_distortion_chebyshev),
        formatter prefers it over sr.method_used."""
        sr = SourceResult(
            dist={**_FAKE_DIST, "method": HD_METHOD_5POINT},
            stage=dict(_FAKE_STAGE),
            method_used=HD_METHOD_CHEBYSHEV,
        )
        result = AnalysisResult(
            per_source={"measurements": sr},
            load_line=ResistiveLoadLine(250.0, 5.0),
            circuit=CIRCUIT_SE,
            params=AmpParams(ub=250, ra=5, ug1_bias=-7.0),
        )
        html = tab.render(result)
        # dist['method']='5point' wins over method_used='chebyshev'
        assert t("amp.opt_method_used",
                 method=method_label(HD_METHOD_5POINT)) in html

    def test_render_with_nfb(self, tab):
        sr = SourceResult(
            dist=dict(_FAKE_DIST),
            stage=dict(_FAKE_STAGE),
            nfb={"nfb_db": 6.0, "gain_closed": 10.0, "gain_closed_db": 20.0,
                 "zout_closed": 1.5, "df_closed": 3.3},
            sweep_amp=list(_FAKE_SWEEP_AMP),
            sweep_ra=list(_FAKE_SWEEP_RA),
            method_used=HD_METHOD_CHEBYSHEV,
        )
        result = AnalysisResult(
            per_source={"measurements": sr},
            load_line=ResistiveLoadLine(250.0, 5.0),
            circuit=CIRCUIT_SE,
            params=AmpParams(ub=250, ra=5, ug1_bias=-7.0, nfb_db=6.0),
        )
        html = tab.render(result)
        assert "NFB" in html

    def test_render_with_pg2(self, tab):
        sr = SourceResult(
            dist=dict(_FAKE_DIST),
            pg2_mw=500.0,
            sweep_amp=list(_FAKE_SWEEP_AMP),
            sweep_ra=list(_FAKE_SWEEP_RA),
            method_used=HD_METHOD_CHEBYSHEV,
        )
        result = AnalysisResult(
            per_source={"measurements": sr},
            load_line=ResistiveLoadLine(250.0, 5.0),
            circuit=CIRCUIT_SE,
            params=AmpParams(ub=250, ra=5, ug1_bias=-7.0),
        )
        html = tab.render(result)
        assert "Pg2" in html


# ═══════════════════════════════════════════════════════════════════
# 2. RENDER PP RESULTS
# ═══════════════════════════════════════════════════════════════════

class TestRenderPP:
    """Test render() for Push-Pull circuits."""

    def test_pp_render_returns_html(self, tab):
        html = tab.render(_make_pp_result())
        assert isinstance(html, str)

    def test_pp_contains_balance_error(self, tab):
        html = tab.render(_make_pp_result())
        assert "1.2" in html  # balance_error

    def test_pp_contains_thd(self, tab):
        html = tab.render(_make_pp_result())
        assert "0.58" in html  # THD

    def test_pp_shows_hd_method_line(self, tab):
        """PP result must show 'HD method: <name>' line.
        _make_pp_result has pp_dist without 'method' key → no line shown
        because formatter only emits when pp_dist['method'] is truthy."""
        # Inject method key
        sr = SourceResult(headroom=dict(_FAKE_HEADROOM))
        result = AnalysisResult(
            per_source={"measurements": sr},
            pp_dist={
                "hd2": 0.5, "hd3": 0.3, "thd": 0.58, "pout_mw": 5000.0,
                "balance_error": 1.2,
                "method": HD_METHOD_CHEBYSHEV_PP,
            },
            load_line=PushPullLoadLine(250.0, 8.0),
            circuit=CIRCUIT_PP,
            params=AmpParams(ub=250, ra=8, ug1_bias=-7.0),
        )
        html = tab.render(result)
        # the pair variant of a method goes by the name of the method
        assert t("amp.opt_method_used",
                 method=method_label(HD_METHOD_CHEBYSHEV_PP)) in html
        assert HD_METHOD_CHEBYSHEV_PP not in html


# ═══════════════════════════════════════════════════════════════════
# 3. ERROR STATES
# ═══════════════════════════════════════════════════════════════════

class TestErrors:
    """Test error display."""

    def test_no_data_error(self, tab):
        html = tab.render(AnalysisResult(error=VIEW_ERR_NO_DATA))
        assert t("amp.no_data") in html

    def test_pp_no_tube_b_error(self, tab):
        html = tab.render(AnalysisResult(error=ENGINE_ERR_PP_NO_TUBE_B))
        assert t("amp.pp_no_tube_b") in html

    def test_unknown_error(self, tab):
        html = tab.render(AnalysisResult(error="some_weird_error"))
        assert t("amp.analysis_failed") in html


# ═══════════════════════════════════════════════════════════════════
# 4. PLOT DATA
# ═══════════════════════════════════════════════════════════════════

class TestPlotData:
    """Verify plots are populated by render()."""

    def test_thd_pout_has_items_after_render(self, tab):
        tab.render(_make_se_result())
        items = tab.thd_pout_plot.getPlotItem().listDataItems()
        assert len(items) > 0

    @pytest.mark.parametrize("swing, marked", [(MIN_SWING_V, [MIN_SWING_V]),
                                               (0.0, [])])
    def test_the_swing_set_is_marked_on_the_thd_plot(self, tab, swing, marked):
        """A swing set, from the threshold up, stands as a line at its
        place on the plot over the swing; unset, there is none."""
        import pyqtgraph as pg
        result = _make_se_result()
        result.params.half_swing = swing
        tab.render(result)
        upright = [item.value() for item in tab.thd_pout_plot.getPlotItem().items
                   if isinstance(item, pg.InfiniteLine) and item.angle == 90
                   and item.isVisible()]     # the marker's own line hides
        assert upright == pytest.approx(marked)

    def test_hd_ra_has_items_after_render(self, tab):
        tab.render(_make_se_result())
        items = tab.hd_ra_plot.getPlotItem().listDataItems()
        assert len(items) > 0

    @staticmethod
    def _notes_of_the_ra_plot(tab) -> dict:
        """``{first word of the note: (its Ra, the side of the point it
        is tied by)}`` of the notes of the Ra plot."""
        import pyqtgraph as pg
        return {note.toPlainText().split()[0]:
                (note.pos().x(), note.anchor[0])
                for note in tab.hd_ra_plot.getPlotItem().items
                if isinstance(note, pg.TextItem)
                and note.toPlainText().startswith(("min", "max"))}

    def test_a_note_at_the_right_end_of_the_sweep_stands_to_the_left(
            self, tab):
        """A note to the right of a point at the right end of the sweep
        runs off the plot — and off the page of a report."""
        # THD falls and the power rises with the load: both extremes
        # stand at the right end
        sweep = [{"ra": ra, "thd": 10.0 - ra, "hd2": 9.0 - ra, "hd3": 0.5,
                  "pout_mw": 100.0 * ra} for ra in (1.0, 2.0, 3.0, 4.0)]
        tab.hd_ra_plot.rows = sweep
        tab.hd_ra_plot.mark_the_extremes([row["ra"] for row in sweep], [row["thd"] for row in sweep])
        notes = self._notes_of_the_ra_plot(tab)
        assert notes == {"min": (4.0, 1), "max": (4.0, 1)}

    def test_a_note_at_the_left_end_of_the_sweep_stands_to_the_right(
            self, tab):
        sweep = [{"ra": ra, "thd": 1.0 + ra, "hd2": ra, "hd3": 0.5,
                  "pout_mw": 500.0 - 100.0 * ra}
                 for ra in (1.0, 2.0, 3.0, 4.0)]
        tab.hd_ra_plot.rows = sweep
        tab.hd_ra_plot.mark_the_extremes([row["ra"] for row in sweep], [row["thd"] for row in sweep])
        notes = self._notes_of_the_ra_plot(tab)
        assert notes == {"min": (1.0, 0), "max": (1.0, 0)}

    def test_empty_sweep_no_crash(self, tab):
        sr = SourceResult(
            dist=dict(_FAKE_DIST),
            sweep_amp=[],
            sweep_ra=[],
            method_used=HD_METHOD_5POINT,
        )
        result = AnalysisResult(
            per_source={"measurements": sr},
            load_line=ResistiveLoadLine(250.0, 5.0),
            circuit=CIRCUIT_SE,
            params=AmpParams(ub=250, ra=5, ug1_bias=-7.0),
        )
        html = tab.render(result)
        assert "THD=3.20%" in html, "the figures are said without the sweeps"

    def test_no_dist_shows_failed(self, tab):
        sr = SourceResult(method_used=HD_METHOD_5POINT)
        result = AnalysisResult(
            per_source={"measurements": sr},
            load_line=ResistiveLoadLine(250.0, 5.0),
            circuit=CIRCUIT_SE,
            params=AmpParams(ub=250, ra=5, ug1_bias=-7.0),
        )
        html = tab.render(result)
        assert html  # Shows "analysis_failed" text


# ═══════════════════════════════════════════════════════════════════
# 5. MULTI-SOURCE OVERLAY
# ═══════════════════════════════════════════════════════════════════

class TestMultiSource:
    """Test multi-source overlay rendering."""

    def _make_multi_result(self):
        sr1 = SourceResult(
            dist=dict(_FAKE_DIST),
            imd=dict(_FAKE_IMD),
            headroom=dict(_FAKE_HEADROOM),
            stage=dict(_FAKE_STAGE),
            sweep_amp=list(_FAKE_SWEEP_AMP),
            sweep_ra=list(_FAKE_SWEEP_RA),
            method_used=HD_METHOD_CHEBYSHEV,
        )
        sr2 = SourceResult(
            dist={**_FAKE_DIST, "hd2": 3.5, "thd": 4.0, "pout_mw": 1100},
            stage={**_FAKE_STAGE, "gain": 18.0},
            sweep_amp=list(_FAKE_SWEEP_AMP),
            sweep_ra=list(_FAKE_SWEEP_RA),
            method_used=HD_METHOD_DFT,
        )
        return AnalysisResult(
            per_source={"measurements": sr1, MODEL_TYPE_KOREN: sr2},
            load_line=ResistiveLoadLine(250.0, 5.0),
            circuit=CIRCUIT_SE,
            params=AmpParams(ub=250, ra=5, ug1_bias=-7.0, sources=["measurements", MODEL_TYPE_KOREN]),
        )

    def test_multi_source_returns_html(self, tab):
        html = tab.render(self._make_multi_result())
        assert isinstance(html, str)
        assert len(html) > 0

    def test_multi_source_has_table(self, tab):
        html = tab.render(self._make_multi_result())
        assert "<table" in html

    def test_multi_source_has_delta(self, tab):
        """The last column: by how much the second source reads above (+)
        or below (-) the first, in percent of the first."""
        html = tab.render(self._make_multi_result())
        assert "<th>Δ%</th></tr>" in html
        for cells in (("2.80", "3.50", "+25.0%"),         # HD2
                      ("3.20", "4.00", "+25.0%"),         # THD
                      ("1.250", "1.100", "-12.0%"),       # Pout
                      ("20.0", "18.0", "-10.0%")):        # gain
            row = "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>"
            assert row in html, cells

    def test_multi_source_has_both_names(self, tab):
        """In the words of the interface, not by the codes of the sources."""
        from app.amplifier_tab import source_label
        from lm19.constants import MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS
        html = tab.render(self._make_multi_result())
        for source in (SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN):
            assert f">{source_label(source)}</th>" in html

    def test_multi_source_plots_populated(self, tab):
        tab.render(self._make_multi_result())
        thd_items = tab.thd_pout_plot.getPlotItem().listDataItems()
        assert len(thd_items) >= 2  # At least 2 THD curves


# ═══════════════════════════════════════════════════════════════════
# 6. FORMAT EDGE CASES
# ═══════════════════════════════════════════════════════════════════

class TestFormatEdgeCases:
    """Edge cases in results formatting."""

    def test_swing_clamped_message(self, tab):
        """Manual swing clamped shows warning."""
        sr = SourceResult(
            dist={
                **_FAKE_DIST,
                "manual_swing_clamped": True,
                "requested_half_swing": 5.0,
                "half_swing": 3.0,
            },
            sweep_amp=list(_FAKE_SWEEP_AMP),
            sweep_ra=list(_FAKE_SWEEP_RA),
            method_used=HD_METHOD_CHEBYSHEV,
        )
        result = AnalysisResult(
            per_source={"measurements": sr},
            load_line=ResistiveLoadLine(250.0, 5.0),
            circuit=CIRCUIT_SE,
            params=AmpParams(ub=250, ra=5, ug1_bias=-7.0, half_swing=5.0),
        )
        html = tab.render(result)
        assert "5.0" in html  # requested
        assert "3.0" in html  # actual

    def test_insufficient_signal_message(self, tab):
        """Insufficient signal shows warning."""
        sr = SourceResult(
            dist={
                **_FAKE_DIST,
                "insufficient_signal": True,
            },
            sweep_amp=list(_FAKE_SWEEP_AMP),
            sweep_ra=list(_FAKE_SWEEP_RA),
            method_used=HD_METHOD_CHEBYSHEV,
        )
        result = AnalysisResult(
            per_source={"measurements": sr},
            load_line=ResistiveLoadLine(250.0, 5.0),
            circuit=CIRCUIT_SE,
            params=AmpParams(ub=250, ra=5, ug1_bias=-7.0),
        )
        html = tab.render(result)
        assert html  # non-empty

    def test_multi_source_missing_dist_no_crash(self, tab):
        """One source has dist, another doesn't → no crash, delta shows —."""
        sr1 = SourceResult(
            dist=dict(_FAKE_DIST),
            sweep_amp=list(_FAKE_SWEEP_AMP),
            sweep_ra=list(_FAKE_SWEEP_RA),
            method_used=HD_METHOD_CHEBYSHEV,
        )
        sr2 = SourceResult(method_used=HD_METHOD_DFT)  # No dist
        result = AnalysisResult(
            per_source={"measurements": sr1, MODEL_TYPE_KOREN: sr2},
            load_line=ResistiveLoadLine(250.0, 5.0),
            circuit=CIRCUIT_SE,
            params=AmpParams(ub=250, ra=5, ug1_bias=-7.0, sources=["measurements", MODEL_TYPE_KOREN]),
        )
        html = tab.render(result)
        assert "—" in html  # dash for missing values

    def test_multi_source_zero_ref_value_no_crash(self, tab):
        """ref_val=0 in delta calc → shows — instead of division error."""
        sr1 = SourceResult(
            dist={**_FAKE_DIST, "hd2": 0.0, "hd3": 0.0, "thd": 0.0},
            sweep_amp=list(_FAKE_SWEEP_AMP),
            sweep_ra=list(_FAKE_SWEEP_RA),
            method_used=HD_METHOD_CHEBYSHEV,
        )
        sr2 = SourceResult(
            dist={**_FAKE_DIST, "hd2": 1.0, "hd3": 0.5, "thd": 1.1},
            sweep_amp=list(_FAKE_SWEEP_AMP),
            sweep_ra=list(_FAKE_SWEEP_RA),
            method_used=HD_METHOD_DFT,
        )
        result = AnalysisResult(
            per_source={"measurements": sr1, MODEL_TYPE_KOREN: sr2},
            load_line=ResistiveLoadLine(250.0, 5.0),
            circuit=CIRCUIT_SE,
            params=AmpParams(ub=250, ra=5, ug1_bias=-7.0, sources=["measurements", MODEL_TYPE_KOREN]),
        )
        html = tab.render(result)
        assert html  # No division by zero crash

    def test_pp_no_pp_dist_shows_failed(self, tab):
        """PP result without pp_dist → analysis_failed."""
        sr = SourceResult(
            headroom=dict(_FAKE_HEADROOM),
            sweep_amp=list(_FAKE_SWEEP_AMP),
            method_used=HD_METHOD_5POINT,
        )
        result = AnalysisResult(
            per_source={"measurements": sr},
            pp_dist=None,  # Missing!
            load_line=PushPullLoadLine(250.0, 8.0),
            circuit=CIRCUIT_PP,
            params=AmpParams(ub=250, ra=5, ug1_bias=-7.0, circuit=CIRCUIT_PP, pp_raa=8.0),
        )
        html = tab.render(result)
        assert html  # Shows analysis_failed text

    def test_source_color_known(self, tab):
        """Known sources get their defined colors."""
        from app.ui_theme import SOURCE_COLORS, source_color
        color = source_color("measurements")
        assert color == SOURCE_COLORS["measurements"]

    def test_source_color_unknown(self, tab):
        """Unknown source gets default color."""
        from app.ui_theme import SOURCE_COLOR_DEFAULT, source_color
        color = source_color("unknown_source")
        assert color == SOURCE_COLOR_DEFAULT

    def test_clear_resets_both_plots(self, tab):
        tab.render(_make_se_result())
        tab.clear()
        items1 = tab.thd_pout_plot.getPlotItem().listDataItems()
        items2 = tab.hd_ra_plot.getPlotItem().listDataItems()
        assert len(items1) == 0
        assert len(items2) == 0


class TestHD45Display:
    """HD4/HD5 display in text results and plots."""

    def test_hd45_above_threshold_shown_in_text(self, tab):
        """HD4/HD5 >= 0.1% appear in results HTML."""
        dist = {**_FAKE_DIST, "hd4": 0.5, "hd5": 0.3}
        sr = SourceResult(
            dist=dist,
            headroom=dict(_FAKE_HEADROOM),
            sweep_amp=list(_FAKE_SWEEP_AMP),
            sweep_ra=list(_FAKE_SWEEP_RA),
            method_used=HD_METHOD_CHEBYSHEV,
        )
        result = AnalysisResult(
            per_source={"measurements": sr},
            load_line=ResistiveLoadLine(250.0, 5.0),
            circuit=CIRCUIT_SE,
            params=AmpParams(ub=250, ra=5, ug1_bias=-7.0),
        )
        html = tab.render(result)
        assert "HD4=0.50%" in html
        assert "HD5=0.30%" in html

    def test_hd45_below_threshold_hidden_in_text(self, tab):
        """HD4/HD5 < 0.1% do not appear in results HTML."""
        dist = {**_FAKE_DIST, "hd4": 0.05, "hd5": 0.01}
        sr = SourceResult(
            dist=dist,
            headroom=dict(_FAKE_HEADROOM),
            sweep_amp=list(_FAKE_SWEEP_AMP),
            sweep_ra=list(_FAKE_SWEEP_RA),
            method_used=HD_METHOD_CHEBYSHEV,
        )
        result = AnalysisResult(
            per_source={"measurements": sr},
            load_line=ResistiveLoadLine(250.0, 5.0),
            circuit=CIRCUIT_SE,
            params=AmpParams(ub=250, ra=5, ug1_bias=-7.0),
        )
        html = tab.render(result)
        assert "HD4" not in html
        assert "HD5" not in html

    def test_hd45_absent_no_crash(self, tab):
        """Missing hd4/hd5 in dist dict does not crash."""
        sr = SourceResult(
            dist=dict(_FAKE_DIST),  # no hd4/hd5 keys
            headroom=dict(_FAKE_HEADROOM),
            sweep_amp=list(_FAKE_SWEEP_AMP),
            sweep_ra=list(_FAKE_SWEEP_RA),
            method_used=HD_METHOD_5POINT,
        )
        result = AnalysisResult(
            per_source={"measurements": sr},
            load_line=ResistiveLoadLine(250.0, 5.0),
            circuit=CIRCUIT_SE,
            params=AmpParams(ub=250, ra=5, ug1_bias=-7.0),
        )
        html = tab.render(result)
        assert html  # no crash, non-empty

    def test_interp_sweep_basic(self, tab):
        """Crosshair interpolation between two sweep points."""
        tab.hd_ra_plot.rows = [
            {"ra": 5.0, "thd": 3.0, "hd2": 2.0, "pout_mw": 1000, "gain": 10.0, "zout": 4.0, "pa_mw": 2000},
            {"ra": 10.0, "thd": 2.0, "hd2": 1.0, "pout_mw": 500, "gain": 20.0, "zout": 8.0, "pa_mw": 1500},
        ]
        interp = tab.hd_ra_plot.row_at(7.5)
        assert interp is not None
        assert abs(interp["thd"] - 2.5) < 0.01
        assert abs(interp["gain"] - 15.0) < 0.01

    def test_interp_sweep_out_of_range(self, tab):
        """Out-of-range Ra returns None."""
        tab.hd_ra_plot.rows = [
            {"ra": 5.0, "thd": 3.0},
            {"ra": 10.0, "thd": 2.0},
        ]
        assert tab.hd_ra_plot.row_at(1.0) is None
        assert tab.hd_ra_plot.row_at(15.0) is None

    def test_interp_sweep_empty(self, tab):
        tab.hd_ra_plot.rows = []
        assert tab.hd_ra_plot.row_at(5.0) is None

    def test_a_click_on_the_plot_gives_the_load_under_it(self, tab):
        """The left button only: the right one opens the menu of the plot."""
        tab.render(_make_se_result())
        view = tab.hd_ra_plot.getViewBox()
        view.updateAutoRange()
        clicked = []
        tab.ra_clicked.connect(clicked.append)
        for ra, button in ((4.0, Qt.MouseButton.LeftButton),
                           (6.0, Qt.MouseButton.RightButton),
                           (7.0, Qt.MouseButton.LeftButton)):
            at = view.mapViewToScene(QPointF(ra, 2.0))
            tab.hd_ra_plot.scene().sigMouseClicked.emit(SimpleNamespace(
                button=lambda: button, scenePos=lambda: at))
        assert clicked == pytest.approx([4.0, 7.0])

    def test_ra_markers_rendered(self, tab):
        """Min THD and max Pout markers rendered without crash."""
        sr = SourceResult(
            dist=dict(_FAKE_DIST),
            headroom=dict(_FAKE_HEADROOM),
            sweep_amp=list(_FAKE_SWEEP_AMP),
            sweep_ra=list(_FAKE_SWEEP_RA),
            method_used=HD_METHOD_CHEBYSHEV,
        )
        result = AnalysisResult(
            per_source={"measurements": sr},
            load_line=ResistiveLoadLine(250.0, 5.0),
            circuit=CIRCUIT_SE,
            params=AmpParams(ub=250, ra=5, ug1_bias=-7.0),
        )
        tab.render(result)
        # Check that plot has items (curves + markers + lines)
        items = tab.hd_ra_plot.getPlotItem().listDataItems()
        assert len(items) > 3  # HD2, HD3, THD + at least markers

    def test_an_empty_sweep_of_the_load_takes_the_last_one_away(self, tab):
        """An empty sweep_ra leaves no curve and no marker of the sweep
        drawn before it."""
        tab.render(_make_se_result())
        assert tab.hd_ra_plot.getPlotItem().listDataItems()
        sr = SourceResult(
            dist=dict(_FAKE_DIST),
            headroom=dict(_FAKE_HEADROOM),
            sweep_amp=list(_FAKE_SWEEP_AMP),
            sweep_ra=[],
            method_used=HD_METHOD_CHEBYSHEV,
        )
        result = AnalysisResult(
            per_source={SOURCE_MEASUREMENTS: sr},
            load_line=ResistiveLoadLine(250.0, 5.0),
            circuit=CIRCUIT_SE,
            params=AmpParams(ub=250, ra=5, ug1_bias=-7.0),
        )
        tab.render(result)
        assert tab.hd_ra_plot.getPlotItem().listDataItems() == []

    def test_chebyshev_limited_notice_shown(self, tab):
        """When Chebyshev max_harmonic < 9, notice is shown."""
        dist = {**_FAKE_DIST, "method": HD_METHOD_CHEBYSHEV, "max_harmonic": 5}
        sr = SourceResult(
            dist=dist,
            headroom=dict(_FAKE_HEADROOM),
            sweep_amp=list(_FAKE_SWEEP_AMP),
            sweep_ra=list(_FAKE_SWEEP_RA),
            method_used=HD_METHOD_CHEBYSHEV,
        )
        result = AnalysisResult(
            per_source={"measurements": sr},
            load_line=ResistiveLoadLine(250.0, 5.0),
            circuit=CIRCUIT_SE,
            params=AmpParams(ub=250, ra=5, ug1_bias=-7.0),
        )
        html = tab.render(result)
        assert "HD2" in html
        assert "HD5" in html  # "HD2–HD5" in the limited notice

    def test_chebyshev_full_no_notice(self, tab):
        """When Chebyshev max_harmonic == 9, no limitation notice."""
        dist = {**_FAKE_DIST, "method": HD_METHOD_CHEBYSHEV, "max_harmonic": 9}
        sr = SourceResult(
            dist=dist,
            headroom=dict(_FAKE_HEADROOM),
            sweep_amp=list(_FAKE_SWEEP_AMP),
            sweep_ra=list(_FAKE_SWEEP_RA),
            method_used=HD_METHOD_CHEBYSHEV,
        )
        result = AnalysisResult(
            per_source={"measurements": sr},
            load_line=ResistiveLoadLine(250.0, 5.0),
            circuit=CIRCUIT_SE,
            params=AmpParams(ub=250, ra=5, ug1_bias=-7.0),
        )
        html = tab.render(result)
        # No "chebyshev_limited" key content — "need more" should not appear
        assert "need more" not in html.lower()

    def test_hd45_in_pp_results(self, tab):
        """HD4/HD5 shown in PP results when above threshold."""
        pp_dist = {
            "hd2": 0.5, "hd3": 2.0, "hd4": 0.2, "hd5": 0.15,
            "thd": 2.1, "pout_mw": 2000,
            "balance_error": 1.0,
        }
        # PP render needs at least one source in per_source to pass the empty check
        sr = SourceResult(
            dist=dict(_FAKE_DIST),
            sweep_amp=list(_FAKE_SWEEP_AMP),
            sweep_ra=[],
        )
        result = AnalysisResult(
            per_source={"measurements": sr},
            pp_dist=pp_dist,
            load_line=PushPullLoadLine(250.0, 8.0),
            circuit=CIRCUIT_PP,
            params=AmpParams(ub=250, ra=5, ug1_bias=-7.0, circuit=CIRCUIT_PP, pp_raa=8.0),
        )
        html = tab.render(result)
        assert "HD4=0.20%" in html
        assert "HD5=0.15%" in html


class TestTheWidthOfTheLines:

    def test_is_that_of_the_box_of_the_window(self, qapp):
        tab, box = AmplifierTab(), QDoubleSpinBox()
        tab.set_line_width_spin(box)
        for width in (1.0, 3.5):
            box.setValue(width)
            for plot in (tab.thd_pout_plot, tab.hd_ra_plot, tab.pareto_plot):
                assert plot._pen("#ffffff").widthF() == width


class TestParetoPlot:
    """Pareto rendering on left plot."""

    def _make_opt_result(self):
        from lm19.optimizer import OptPoint, OptimizerResult
        pts = [
            OptPoint(ub=250, ug2=0, ug1=-5, ra=5, thd=1.0, hd2=0.8, hd3=0.3,
                     pout_mw=500, pa_mw=2000, ia_0=10, ua_0=200, amp_class="A", max_swing=3.0),
            OptPoint(ub=250, ug2=0, ug1=-7, ra=10, thd=2.0, hd2=1.5, hd3=0.8,
                     pout_mw=1200, pa_mw=1800, ia_0=8, ua_0=225, amp_class="A", max_swing=4.0),
            OptPoint(ub=250, ug2=0, ug1=-9, ra=15, thd=3.5, hd2=2.5, hd3=1.5,
                     pout_mw=2000, pa_mw=1500, ia_0=6, ua_0=250, amp_class="AB", max_swing=5.0),
        ]
        return OptimizerResult(
            grid_points=pts,
            pareto_front=pts,
            best=pts[0],
            refined=pts[0],
        )

    def test_render_pareto_no_crash(self, tab):
        opt = self._make_opt_result()
        tab.render_pareto(opt)
        assert tab._left_stack.currentWidget() is tab.pareto_plot

    def test_clear_pareto_restores_mode(self, tab):
        opt = self._make_opt_result()
        tab.render_pareto(opt)
        tab.clear_pareto()
        assert tab._left_stack.currentWidget() is tab.thd_pout_plot

    def test_pareto_data_stored(self, tab):
        opt = self._make_opt_result()
        tab.render_pareto(opt)
        assert len(tab.pareto_plot.points) == 3

    def test_a_failed_run_takes_the_last_front_away(self, tab):
        from lm19.optimizer import OptimizerResult
        tab.render_pareto(self._make_opt_result())
        assert tab.pareto_plot.points
        tab.render_pareto(OptimizerResult(error=OPT_ERR_NO_VALID_POINTS))
        assert tab.pareto_plot.points == []
        assert tab.pareto_plot.getPlotItem().listDataItems() == []
