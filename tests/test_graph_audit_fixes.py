"""The graphs show what was computed.

Pins:
  1.  Pa map: a REAL Pa_max isoline (a curve item on the plot of the
      map, drawn at the level in watts 1:1 with the grid) — previously
      only a text label was drawn and the pen/array were dead code.
  2.  Isolines do not leak between re-renders and are removed by
      renderer.clear() (_remove_overlay_items).
  3.  Geometry: the isoline lies between known Ua values
      (discriminates lost transposition / a foreign grid).
  4.  Gm map: the nominal_s parameter revived — an S_nom isoline.
  5.  Rp/mu hover markers and images hold the values as computed; the
      colour scale ends at percentiles of the map (display contrast
      only; the tooltip must show the computed value).
  6.  Amp tooltips/extremum markers: source label in multi-source
      (previously the first source was shown silently).
  7.  Dead _render_thd_pout/_render_hd_ra removed (they carried a
      units bug: raw mW on a W axis) — negative pin.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pytest
from tests._plots import full_renderer, show_the_sweep
from lm19.constants import MODEL_TYPE_DEMPWOLF, MODEL_TYPE_KOREN
from lm19.curve_data import CURVE_GM, CURVE_MU, CURVE_PA, CURVE_RP


pytestmark = [pytest.mark.smoke_ui]


# ── Module local helpers ──

UA_VALS = [50.0, 100.0, 150.0, 200.0, 250.0, 300.0]
UG1_VALS = [-1.0, -2.0, -3.0, -4.0]
# A nominal slope the grid of _gm_points() crosses (its slope runs from
# 1 to 6 mA/V): a level the data never reach draws no line.
_S_NOM_MA_V = 2.5
# The current step of the one flat cell of _gm_points() and the plate
# resistance it reads as over the 50 V between its anode voltages.
_FLAT_STEP_MA = 0.06
_FLAT_RP_KOHM = 50.0 / _FLAT_STEP_MA


def _flat_ia_points(ia_ma: float = 20.0) -> List[Dict]:
    """Ia identical everywhere → Pa = Ua·Ia/1000 depends on Ua ONLY.

    Pa runs 1.0…6.0 W over UA_VALS — a Pa_max level between two known
    Ua columns pins the iso-line's position/orientation.
    """
    return [{"ua": ua, "ug1": ug1, "ia": ia_ma, "ug2": 0.0, "series_id": 0}
            for ug1 in UG1_VALS for ua in UA_VALS]


def _gm_points(flat: Tuple[float, ...] = (-2.0,)) -> List[Dict]:
    """Physically plausible grid with extreme-Rp cells.

    Ia grows with Ua (slope (5+ug1)/50 mA/V → Rp ≈ 12…50 kΩ) except on
    the ``flat`` levels between Ua 250→300, where the current rises by
    ``_FLAT_STEP_MA`` — a step the reading still resolves — giving
    Rp = 50 V / 0.06 mA, far beyond the 95th percentile of the map
    (a single cell of 20 for one level). µ stands between two levels and
    takes the conductance of both: its one extreme cell needs two flat
    levels, one beside the other. (Read in hundredths: on whole tenths the
    readings would be those of a file that has no smaller step.)
    """
    pts = []
    for ug1 in UG1_VALS:
        for ua in UA_VALS:
            ia = (5.0 + ug1) * ua / 50.0 + 8.03
            if ug1 in flat and ua == 300.0:
                ia = (5.0 + ug1) * 250.0 / 50.0 + 8.03 + _FLAT_STEP_MA
            pts.append({"ua": ua, "ug1": ug1, "ia": ia, "ug2": 0.0,
                        "series_id": 0})
    return pts


def _iso_items(overlay_items):
    import pyqtgraph as pg
    return [it for it in overlay_items if isinstance(it, pg.PlotCurveItem)]


def _iso_on(plot):
    """The iso-lines that stand on the plot of a map."""
    import pyqtgraph as pg
    return [item for item in plot.getPlotItem().items
            if isinstance(item, pg.PlotCurveItem)]


def _path_xy(iso):
    """(Ua, Ug1) ends of the strokes of the iso-line."""
    xs, ys = iso.getData()
    return list(zip(xs.tolist(), ys.tolist()))


# ======================================================================
# 1-3. Pa_max iso-line
# ======================================================================


@pytest.mark.usefixtures("qapp")
class TestPaMaxIsoLine:

    def test_iso_created_level_parent_and_label(self):
        import pyqtgraph as pg
        r = full_renderer()
        r.render_pa_map(_flat_ia_points(), pa_max=2.5)
        isos = _iso_items(r.maps[CURVE_PA].marks)
        assert len(isos) == 1
        # watts, 1:1 with pa_grid: 2.5 W is halfway between the columns
        # of 2.0 W (Ua 100 V) and 3.0 W (Ua 150 V)
        assert {round(x, 9) for x, _ in _path_xy(isos[0])} == {125.0}
        assert isos[0] in _iso_on(r.maps[CURVE_PA].plot)
        labels = [it for it in r.maps[CURVE_PA].marks
                  if isinstance(it, pg.TextItem)]
        assert labels and "Pa_max=2.5" in labels[0].textItem.toPlainText()

    def test_the_label_can_be_read_and_names_a_tube_that_is_not_the_selected(self):
        """Dark red on the violet of a cold corner, and not a word of whose
        limit it was."""
        import pyqtgraph as pg
        for limits_of, text in ((None, "Pa_max=2.5W"), ("EL84", "Pa_max=2.5W · EL84")):
            r = full_renderer()
            r.render_pa_map(_flat_ia_points(), pa_max=2.5, limits_of=limits_of)
            label = next(it for it in r.maps[CURVE_PA].marks if isinstance(it, pg.TextItem))
            assert label.textItem.toPlainText() == text
            ground = label.fill.color()
            assert ground.lightnessF() > 0.9 and ground.alphaF() > 0.8

    def test_iso_geometry_between_known_ua_columns(self):
        """Pa depends on Ua only → the iso-line must be a straight cut
        between the Ua=100 (2.0 W) and Ua=150 (3.0 W) columns, spanning
        all Ug1 rows. A lost transpose / wrong grid flips the axes."""
        r = full_renderer()
        r.render_pa_map(_flat_ia_points(ia_ma=20.0), pa_max=2.5)
        iso = _iso_items(r.maps[CURVE_PA].marks)[0]
        pts = _path_xy(iso)
        assert pts, "iso-line produced an empty path"
        xs = [x for x, _ in pts]
        ys = [y for _, y in pts]
        # Level 2.5 W lies between Ua 100 V (2.0 W) and 150 V (3.0 W).
        assert 100.0 <= min(xs) and max(xs) <= 150.0, (min(xs), max(xs))
        # ...and the cut spans the Ug1 rows (-4 .. -1 V).
        assert max(ys) - min(ys) >= 2.0, (min(ys), max(ys))

    def test_no_iso_without_pa_max(self):
        r = full_renderer()
        r.render_pa_map(_flat_ia_points(), pa_max=None)
        assert _iso_items(r.maps[CURVE_PA].marks) == []
        assert _iso_on(r.maps[CURVE_PA].plot) == []

    def test_iso_above_data_range_no_crash(self):
        r = full_renderer()
        r.render_pa_map(_flat_ia_points(), pa_max=999.0)
        # nothing to draw — no line, no crash
        assert _iso_items(r.maps[CURVE_PA].marks) == []
        assert _iso_on(r.maps[CURVE_PA].plot) == []

    def test_rerender_does_not_leak_isolines(self):
        """The cleanup helper must take the line of the last render off
        the plot, else lines pile up render after render."""
        r = full_renderer()
        for _ in range(3):
            r.render_pa_map(_flat_ia_points(), pa_max=2.5)
        assert len(_iso_on(r.maps[CURVE_PA].plot)) == 1
        assert len(_iso_items(r.maps[CURVE_PA].marks)) == 1

    def test_clear_detaches_isolines(self):
        r = full_renderer()
        r.render_pa_map(_flat_ia_points(), pa_max=2.5)
        r.clear()
        assert _iso_on(r.maps[CURVE_PA].plot) == []
        assert r.maps[CURVE_PA].marks == []


# ======================================================================
# 4. S-nominal iso-line on the Gm map
# ======================================================================


@pytest.mark.usefixtures("qapp")
class TestGmNominalIso:

    def test_s_nom_iso_level_parent_and_label(self):
        import pyqtgraph as pg
        r = full_renderer()
        r.render_gm_rp(_gm_points(), nominal_s=_S_NOM_MA_V)
        isos = _iso_items(r.maps[CURVE_GM].marks)
        assert len(isos) == 1
        # mA/V, 1:1 with the gm grid: the slope is Ua / 50, and 2.5 mA/V
        # is halfway between the columns of Ua 100 and 150 V
        assert {round(x, 9) for x, _ in _path_xy(isos[0])} == {125.0}
        assert isos[0] in _iso_on(r.maps[CURVE_GM].plot)
        labels = [it for it in r.maps[CURVE_GM].marks
                  if isinstance(it, pg.TextItem)]
        assert labels and "S nom=" in labels[0].textItem.toPlainText()

    def test_no_iso_without_nominal_s(self):
        r = full_renderer()
        r.render_gm_rp(_gm_points(), nominal_s=None)
        assert _iso_items(r.maps[CURVE_GM].marks) == []

    def test_rerender_does_not_leak(self):
        r = full_renderer()
        for _ in range(3):
            r.render_gm_rp(_gm_points(), nominal_s=_S_NOM_MA_V)
        assert len(_iso_on(r.maps[CURVE_GM].plot)) == 1


# ======================================================================
# 5. Rp/µ hover markers get UNCLIPPED grids
# ======================================================================


@pytest.mark.usefixtures("qapp")
class TestUnclippedMarkerGrids:

    def test_rp_marker_reports_computed_value_not_clipped(self):
        """The colour scale ends below the extreme cell for contrast;
        the tooltip grid and the image keep the computed value."""
        r = full_renderer()
        r.render_gm_rp(_gm_points())
        marker_max = np.nanmax(r.maps[CURVE_RP].marker._z_grid)
        assert marker_max == pytest.approx(_FLAT_RP_KOHM)
        assert np.nanmax(r.maps[CURVE_RP].image.image) == pytest.approx(marker_max)
        scale_top = r.maps[CURVE_RP].image.getLevels()[1]
        assert scale_top < marker_max / 2, (
            f"the scale is stretched to the extreme: {scale_top:.1f} vs "
            f"{marker_max:.1f}")

    def test_mu_marker_reports_computed_value_not_clipped(self):
        r = full_renderer()
        r.render_gm_rp(_gm_points(flat=(-3.0, -2.0)))
        marker_max = np.nanmax(r.maps[CURVE_MU].marker._z_grid)
        assert np.nanmax(r.maps[CURVE_MU].image.image) == pytest.approx(marker_max)
        assert r.maps[CURVE_MU].image.getLevels()[1] < marker_max / 2


# ======================================================================
# 6-7. Amplifier tab: source tags + dead code removed
# ======================================================================


def _measured_tag() -> str:
    """The measured curves as the plots name them."""
    from app.amplifier_tab import source_label
    from lm19.constants import SOURCE_MEASUREMENTS
    return f"[{source_label(SOURCE_MEASUREMENTS)}]"


def _sweep_amp_row(hs: float) -> Dict:
    return {"half_swing": hs, "hd2": 1.0, "hd3": 0.5, "thd": 1.2,
            "pout_mw": 1000.0 * hs}


def _sweep_ra_row(ra: float) -> Dict:
    return {"ra": ra, "hd2": 1.0, "hd3": 0.5, "thd": 1.2 + ra * 0.1,
            "pout_mw": 500.0 * ra}


def _result(source_names: List[str]):
    from lm19.amp_engine import AmpParams, AnalysisResult, SourceResult
    per = {
        name: SourceResult(
            sweep_amp=[_sweep_amp_row(hs) for hs in (2.0, 4.0, 6.0)],
            sweep_ra=[_sweep_ra_row(ra) for ra in (2.0, 5.0, 8.0)],
        )
        for name in source_names
    }
    return AnalysisResult(per_source=per, params=AmpParams())


@pytest.fixture()
def amp_tab(qapp):
    from app.amplifier_tab import AmplifierTab
    return AmplifierTab()


class TestAmpSourceTags:

    def test_single_source_no_tag(self, amp_tab):
        show_the_sweep(amp_tab.thd_pout_plot, _result(["measurements"]))
        assert amp_tab.thd_pout_plot.source is None
        text = amp_tab.thd_pout_plot.readout_text(3.0, _sweep_amp_row(3.0))
        assert "[" not in text

    def test_multi_source_tooltip_tagged_with_first_source(self, amp_tab):
        show_the_sweep(amp_tab.thd_pout_plot, _result(["measurements", MODEL_TYPE_DEMPWOLF]))
        assert amp_tab.thd_pout_plot.source == "measurements"
        text = amp_tab.thd_pout_plot.readout_text(3.0, _sweep_amp_row(3.0))
        assert text.startswith(f"<b>{_measured_tag()}</b>")

    def test_multi_then_single_resets_tag(self, amp_tab):
        """Stale tag must not survive a re-render with one source."""
        show_the_sweep(amp_tab.thd_pout_plot, _result(["measurements", MODEL_TYPE_DEMPWOLF]))
        show_the_sweep(amp_tab.thd_pout_plot, _result([MODEL_TYPE_DEMPWOLF]))
        assert amp_tab.thd_pout_plot.source is None

    def test_ra_tooltip_and_markers_tagged(self, amp_tab):
        import pyqtgraph as pg
        show_the_sweep(amp_tab.hd_ra_plot, _result(["measurements", MODEL_TYPE_KOREN]))
        assert amp_tab.hd_ra_plot.source == "measurements"
        text = amp_tab.hd_ra_plot.readout_text(5.0, _sweep_ra_row(5.0))
        assert text.startswith(f"<b>{_measured_tag()}</b>")
        # min-THD / max-Pout extremum labels carry the tag too
        marker_texts = [
            it.textItem.toPlainText()
            for it in amp_tab.hd_ra_plot.getPlotItem().items
            if isinstance(it, pg.TextItem)
        ]
        tagged = [tx for tx in marker_texts if _measured_tag() in tx]
        assert len(tagged) == 2, marker_texts

    def test_ra_single_source_markers_untagged(self, amp_tab):
        import pyqtgraph as pg
        show_the_sweep(amp_tab.hd_ra_plot, _result(["measurements"]))
        assert amp_tab.hd_ra_plot.source is None
        marker_texts = [
            it.textItem.toPlainText()
            for it in amp_tab.hd_ra_plot.getPlotItem().items
            if isinstance(it, pg.TextItem)
        ]
        assert marker_texts and all("[" not in tx for tx in marker_texts)

    def test_clear_plots_resets_tags(self, amp_tab):
        show_the_sweep(amp_tab.thd_pout_plot, _result(["a", "b"]))
        show_the_sweep(amp_tab.hd_ra_plot, _result(["a", "b"]))
        amp_tab.clear()
        assert amp_tab.thd_pout_plot.source is None
        assert amp_tab.hd_ra_plot.source is None
