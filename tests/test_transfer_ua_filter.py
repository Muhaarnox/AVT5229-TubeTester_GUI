"""Transfer tab Ua-slice filter + view presets.

Pins:
  1.  Preset helpers on non-degenerate (non-uniform, shuffled) Ua grids.
  2.  Transfer render fills the per-Ua item store; the Curves-tab twin
      render path must NOT (negative space).
  3.  set_transfer_ua_visibility toggles curve items AND labels, filters
      the transfer snap-marker, leaves 2D/Curves stores untouched.
  4.  Combined Ug2 × Ua predicate — either filter alone must not clobber
      the other, in both application orders.
  5.  Accents: exactly one "≈Ub" label (none when Ub is outside the data
      span); out-of-swing slices dimmed with boundary-inclusive edges;
      halo underlay beneath the dynamic load-line curve.
  6.  PlotManager: choke-point refresh (refresh_ug2_combos → Ua combo),
      preset application, manual edit → Custom, Ub from the amp panel.
  7.  MainWindow wiring: combo signals reach the handlers (dropped
      connect fails here), render_all re-applies the filter, and the
      view combo enumerates ALL registry modes (source-of-truth pin).
  8.  Only the ticked slices are drawn: what is seen is what a drawing of
      them all leaves in sight, and a slice ticked later is drawn then.
"""

from __future__ import annotations

from types import SimpleNamespace

import pyqtgraph as pg
import pytest
from PySide6.QtWidgets import QApplication

from app.plot_lists import (
    DATASHEET_UA_SLICES,
    TRANSFER_VIEW_ALL,
    TRANSFER_VIEW_CUSTOM,
    TRANSFER_VIEW_DATASHEET,
    TRANSFER_VIEW_LOADLINE,
    TRANSFER_VIEW_MODES,
    datasheet_ua_slices,
    loadline_ua_slices,
)
from app.plot_manager import PlotManager
from app.plotting.line_plot import SeriesShown
from i18n_setup import t
from lm19.constants import UA_CLUSTER_THR
from lm19.label_formats import format_label
from tests._plots import line_renderer, texts_on
from tests._sim_rig import wait_for

pytestmark = [pytest.mark.smoke_ui]


# ── Module local helpers ──

# Non-uniform Ua grid (uniform spacing would hide index-arithmetic
# mutations in the datasheet preset).
UA_GRID = [50.0, 90.0, 150.0, 220.0, 300.0]
UG1_GRID = [-1.0, -2.0, -4.0]


def _grid_points(ua_vals=None, ug1_vals=None, ug2_vals=(200.0,),
                 series_id=0):
    """Physically-plausible pentode-ish grid: Ia grows with Ua, drops
    with |Ug1|, scales with Ug2."""
    pts = []
    for ug2 in ug2_vals:
        for ug1 in (ug1_vals or UG1_GRID):
            for ua in (ua_vals or UA_GRID):
                ia = max(0.05, (ua / 40.0) * (5.0 + ug1) * (ug2 / 200.0))
                pts.append({"ua": ua, "ug1": ug1, "ia": ia, "ug2": ug2,
                            "ig2": ia * 0.1, "series_id": series_id})
    return pts


def _render_transfer(r, pts, ub_ref=None, track_sids=None):
    r.render_transfer(pts, SeriesShown(following=track_sids or set()), ub_ref=ub_ref)


def _label_texts(r):
    return [lbl.textItem.toPlainText() for lbl in texts_on(r.transfer_plot)]


# ======================================================================
# 1. Preset helpers (pure logic)
# ======================================================================


class TestPresetHelpers:

    def test_datasheet_even_spacing_includes_endpoints(self):
        # Shuffled, 10 values → indices {0, 2, 4, 7, 9} of the sorted grid.
        vals = [70.0, 10.0, 100.0, 40.0, 90.0, 20.0, 60.0, 30.0, 80.0, 50.0]
        out = datasheet_ua_slices(vals, count=5)
        assert out == [10.0, 30.0, 50.0, 80.0, 100.0]
        # Discriminators: "first five" and "every 2nd" mutants differ.
        assert out != [10.0, 20.0, 30.0, 40.0, 50.0]
        assert out != [10.0, 30.0, 50.0, 70.0, 90.0]

    def test_datasheet_small_grid_returns_all_sorted(self):
        assert datasheet_ua_slices([300.0, 50.0, 150.0]) == [50.0, 150.0,
                                                             300.0]

    def test_datasheet_leaves_out_the_slice_at_no_anode_voltage(self):
        """Most scans start at zero volts: a slice there is a line along
        the axis. The five slices are spread over the rest."""
        vals = [float(v) for v in range(0, 301, 50)]
        out = datasheet_ua_slices(vals, count=5)
        assert out == [50.0, 100.0, 150.0, 250.0, 300.0]
        assert out[0] == 50.0 and out[-1] == 300.0
        # also when there are no more nominals than slices
        assert datasheet_ua_slices([0.0, 100.0, 200.0]) == [100.0, 200.0]

    def test_datasheet_tells_no_voltage_by_the_step_of_the_anode_supply(
            self):
        assert datasheet_ua_slices([0.4, 1.0, 100.0]) == [1.0, 100.0]
        assert datasheet_ua_slices([0.99, 100.0]) == [100.0]

    def test_datasheet_keeps_a_slice_at_zero_when_it_is_all_there_is(self):
        assert datasheet_ua_slices([0.0]) == [0.0]
        assert datasheet_ua_slices([]) == []

    def test_datasheet_default_count_constant(self):
        vals = list(range(1, 21))
        assert len(datasheet_ua_slices([float(v) for v in vals])) == \
            DATASHEET_UA_SLICES

    def test_loadline_nearest_not_floor(self):
        noms = [50.0, 100.0, 150.0, 200.0, 250.0, 300.0]
        # ub=180: nearest is 200 (floor mutant would pick 150).
        assert loadline_ua_slices(noms, 180.0) == [150.0, 200.0, 250.0]

    def test_loadline_clamps_at_both_ends(self):
        noms = [50.0, 100.0, 150.0, 200.0, 250.0, 300.0]
        assert loadline_ua_slices(noms, 10.0) == [50.0, 100.0]
        assert loadline_ua_slices(noms, 1000.0) == [250.0, 300.0]

    def test_loadline_empty(self):
        assert loadline_ua_slices([], 250.0) == []


# ======================================================================
# 2-4. Renderer: store, visibility, combined predicate
# ======================================================================


@pytest.mark.usefixtures("qapp")
class TestUaStoreAndVisibility:

    def test_transfer_render_fills_ua_store(self):
        r = line_renderer()
        _render_transfer(r, _grid_points())
        assert sorted(r.on_transfer.by_anode.keys()) == UA_GRID
        # Each slice registered its curve item AND its label.
        for items in r.on_transfer.by_anode.values():
            assert len(items) >= 2

    def test_curves_tab_twin_does_not_fill_ua_store(self):
        """render_curves(Ia, Ug1) on the CURVES plot is the same code
        path (step=Ua) — it must not feed the Transfer filter store."""
        r = line_renderer()
        r.render_curves(_grid_points(), y_param="Ia", x_param="Ug1")
        assert r.on_transfer.by_anode == {}

    def test_visibility_toggle_hides_curves_and_labels(self):
        r = line_renderer()
        _render_transfer(r, _grid_points())
        r.set_transfer_ua_visibility([150.0], r.ua_cluster_thr)
        for nom, items in r.on_transfer.by_anode.items():
            expect = nom == 150.0
            for item in items:
                assert item.isVisible() is expect, (nom, item)

    def test_visibility_filters_transfer_marker(self):
        r = line_renderer()
        _render_transfer(r, _grid_points())
        n_all = len(r.on_transfer.marker._curves)
        r.set_transfer_ua_visibility([150.0, 300.0], r.ua_cluster_thr)
        n_left = len(r.on_transfer.marker._curves)
        assert 0 < n_left < n_all
        for c in r.on_transfer.marker._curves:
            assert float(c.extra["Ua"][0]) in (150.0, 300.0)

    def test_ua_filter_leaves_2d_and_curves_stores_alone(self):
        r = line_renderer()
        r.render_curves(_grid_points(ug2_vals=(150.0, 250.0)),
                        y_param="Ia", x_param="Ua")  # curves tab, ug2 store
        _render_transfer(r, _grid_points())
        assert r.on_curves.by_screen
        r.set_transfer_ua_visibility([90.0], r.ua_cluster_thr)
        for items in r.on_curves.by_screen.values():
            for item in items:
                assert item.isVisible()

    @pytest.mark.parametrize("ug2_first", [True, False])
    def test_combined_ug2_and_ua_predicate(self, ug2_first):
        """Item visible iff BOTH filters pass — in either apply order.
        A direct setVisible in either setter would clobber the other."""
        r = line_renderer()
        _render_transfer(r, _grid_points(ug2_vals=(150.0, 250.0)))
        assert sorted(r.on_transfer.by_screen.keys()) == [150.0, 250.0]

        def apply_ug2():
            r.set_ug2_visibility([150.0], r.ug2_cluster_thr)

        def apply_ua():
            r.set_transfer_ua_visibility([90.0], r.ua_cluster_thr)

        if ug2_first:
            apply_ug2(); apply_ua()
        else:
            apply_ua(); apply_ug2()

        ug2_ok = {id(i) for i in r.on_transfer.by_screen[150.0]}
        ug2_bad = {id(i) for i in r.on_transfer.by_screen[250.0]}
        for nom, items in r.on_transfer.by_anode.items():
            for item in items:
                in_good_ug2 = id(item) in ug2_ok
                in_bad_ug2 = id(item) in ug2_bad
                expect = (nom == 90.0) and not in_bad_ug2 and (
                    in_good_ug2 or not (in_good_ug2 or in_bad_ug2))
                assert item.isVisible() is expect, (nom, in_good_ug2,
                                                    in_bad_ug2)
        # The marker is left the intersection: that one curve.
        assert [(float(c.extra["Ua"][0]), float(c.extra["Ug2"][0]))
                for c in r.on_transfer.marker._curves] == [(90.0, 150.0)]

    def test_single_point_ua_group_still_dropped(self):
        """Refined lone-Ua points (1 point per slice) draw nothing and
        register nothing — regression guard."""
        r = line_renderer()
        pts = _grid_points()
        pts.append({"ua": 137.0, "ug1": -2.0, "ia": 3.0, "ug2": 200.0,
                    "ig2": 0.3, "series_id": 0})
        _render_transfer(r, pts)
        assert 137.0 not in r.on_transfer.by_anode

    def test_rerender_clears_stale_store(self):
        r = line_renderer()
        _render_transfer(r, _grid_points())
        _render_transfer(r, _grid_points(ua_vals=[60.0, 120.0]))
        assert sorted(r.on_transfer.by_anode.keys()) == [60.0, 120.0]

    def test_triode_path_fills_store_and_filters(self):
        """Triode/track twin: items live in the Ua store ONLY (no Ug2
        store entries) — the filter must still work there."""
        r = line_renderer()
        pts = [{"ua": ua, "ug1": ug1,
                "ia": max(0.05, (ua / 40.0) * (5.0 + ug1)),
                "ug2": 0.0, "ig2": 0.0, "series_id": 0}
               for ug1 in UG1_GRID for ua in UA_GRID]
        # The measurement's own mode reaches the renderer as track_sids
        # (SeriesOnThePlots.following); the lamp selector does not speak
        # for the data.
        _render_transfer(r, pts, track_sids={0})
        assert r.on_transfer.by_screen == {}          # triode: no Ug2 store
        assert sorted(r.on_transfer.by_anode.keys()) == UA_GRID
        r.set_transfer_ua_visibility([220.0], r.ua_cluster_thr)
        for nom, items in r.on_transfer.by_anode.items():
            expect = nom == 220.0
            for item in items:
                assert item.isVisible() is expect, nom
        assert [float(c.extra["Ua"][0]) for c in r.on_transfer.marker._curves] == [220.0]

    def test_track_mode_twin_fills_store_and_filters(self):
        """Triode-CONNECTED twin (track_sids, Ug2 = Ua + offset): reaches
        the same is_triode_eff branch through a different flag path."""
        r = line_renderer()
        pts = [{"ua": ua, "ug1": ug1,
                "ia": max(0.05, (ua / 40.0) * (5.0 + ug1)),
                "ug2": ua + 20.0, "ig2": 0.1, "series_id": 0}
               for ug1 in UG1_GRID for ua in UA_GRID]
        r.render_transfer(pts, SeriesShown(following={0}))
        assert r.on_transfer.by_screen == {}          # track: no Ug2 store
        assert sorted(r.on_transfer.by_anode.keys()) == UA_GRID
        r.set_transfer_ua_visibility([90.0, 300.0], r.ua_cluster_thr)
        for nom, items in r.on_transfer.by_anode.items():
            expect = nom in (90.0, 300.0)
            for item in items:
                assert item.isVisible() is expect, nom


# ======================================================================
# 5. Accents: ≈Ub label, swing dimming, halo
# ======================================================================


@pytest.mark.usefixtures("qapp")
class TestAccents:

    @pytest.mark.parametrize("supply, marked", [
        (230.0, 220.0),
        (UA_GRID[-1] + UA_CLUSTER_THR, UA_GRID[-1]),
        (UA_GRID[-1] + UA_CLUSTER_THR + 0.1, None),
        (UA_GRID[0] - UA_CLUSTER_THR, UA_GRID[0]),
        (UA_GRID[0] - UA_CLUSTER_THR - 0.1, None)],
        ids=["between two", "at the reach of the last", "past it",
             "at the reach of the first", "short of it"])
    def test_the_slice_nearest_to_the_supply_is_marked(self, supply, marked):
        """One slice, and none where the scan does not come to the supply:
        a level reaches as far as the readings of one level may lie apart."""
        r = line_renderer()
        _render_transfer(r, _grid_points(), ub_ref=supply)
        near = t("plot.Ua_near_ub")
        assert [txt for txt in _label_texts(r) if near in txt] == (
            [] if marked is None else [f"{format_label('ua_value', marked)} {near}"])

    def test_out_of_swing_slices_dimmed_boundary_inclusive(self):
        """... with their labels; as the stage of the panel goes, and with no
        stage none is."""
        from lm19.plot_style import TRANSFER_DIM_OPACITY

        def faint():
            return [ua for ua, items in sorted(r.on_transfer.by_anode.items())
                    if [item.opacity() for item in items] == [pytest.approx(TRANSFER_DIM_OPACITY)] * len(items)]

        r = line_renderer()
        r._load_line_analysis = {
            "pt_neg": {"ua": 220.0, "ia": 2.0, "ug1": -3.0},
            "pt_pos": {"ua": 90.0, "ia": 8.0, "ug1": -1.0},
        }
        _render_transfer(r, _grid_points())
        assert sorted(r.on_transfer.by_anode.keys()) == UA_GRID
        assert all(len(items) > 1 for items in r.on_transfer.by_anode.values())     # (a curve and its label)
        assert faint() == [50.0, 300.0]
        r._load_line_analysis = {**r._load_line_analysis, "pt_neg": {"ua": 219.0, "ia": 2.0, "ug1": -3.0}}
        r.draw_qpoint_all()
        assert faint() == [50.0, 220.0, 300.0]
        r._load_line_analysis = None
        r.draw_qpoint_all()
        assert faint() == []
        assert {item.opacity() for items in r.on_transfer.by_anode.values() for item in items} == {1.0}

    def test_a_stage_that_moves_brings_up_no_label_without_a_place(self):
        """Such a label is hidden by its opacity, and that of its slice was put
        in its place: 217 labels for the 100 there was room for."""
        from lm19.plot_style import TRANSFER_DIM_OPACITY

        plot = pg.PlotWidget()
        plot.resize(900, 600)
        plot.show()
        r = line_renderer(transfer_plot=plot)
        close = [dict(p, ia=20.0 + 4.0 * p["ug1"] + 0.002 * p["ua"])
                 for p in _grid_points(ua_vals=[50.0 + 10.0 * n for n in range(26)])]
        _render_transfer(r, close)
        QApplication.processEvents()
        labels = r.on_transfer.labels
        labels.lay_out()
        placed = labels.shown()
        assert 0 < len(placed) < len(labels.asked_for()) == 26
        for swing in ((90.0, 160.0), (200.0, 250.0), None):
            r._load_line_analysis = swing and {
                key: {"ua": ua, "ia": 9.0, "ug1": -2.0} for key, ua in zip(("pt_pos", "pt_neg"), swing)}
            r.draw_qpoint_all()
            for _look in range(2):                  # (and when they are laid out anew)
                assert labels.shown() == placed
                for ua, (*_curves, label) in r.on_transfer.by_anode.items():
                    inside = swing is None or swing[0] <= ua <= swing[1]
                    if label in placed:
                        assert label.opacity() == pytest.approx(1.0 if inside else TRANSFER_DIM_OPACITY), ua
                labels.lay_out()
        plot.close()

    def test_load_line_curve_gets_halo_underlay(self):
        from lm19.plot_style import (
            COLOR_CURVE_HALO,
            LOAD_LINE_CURVE_MIN_WIDTH,
            LOAD_LINE_HALO_EXTRA_W,
        )
        r = line_renderer()
        r._load_line_intersections = [
            {"ua": 250.0, "ug1": -1.0, "ia": 9.0},
            {"ua": 200.0, "ug1": -2.0, "ia": 6.0},
            {"ua": 150.0, "ug1": -4.0, "ia": 3.0},
        ]
        _render_transfer(r, _grid_points())
        halo_rgb = pg.mkColor(COLOR_CURVE_HALO).getRgb()
        halos = [
            it for it in r.transfer_plot.getPlotItem().listDataItems()
            if it.opts.get("pen") is not None
            and pg.mkPen(it.opts["pen"]).color().getRgb() == halo_rgb
            and pg.mkPen(it.opts["pen"]).widthF() >= (
                LOAD_LINE_CURVE_MIN_WIDTH + LOAD_LINE_HALO_EXTRA_W)
        ]
        assert halos, "no halo underlay under the dynamic transfer curve"


# ======================================================================
# 5b. PDF WYSIWYG
# ======================================================================


@pytest.mark.usefixtures("qapp")
class TestPdfWysiwyg:
    """Transfer goes into the PDF as on screen — with the Ua filter on.

    The pin holds an external assumption: the export render
    (``render_plot_pixmap`` -> pyqtgraph ImageExporter) must NOT draw
    hidden items. A silent change of that behavior on a pyqtgraph
    upgrade would produce an 'all slices' report without a single
    change in our code.
    """

    def test_export_pixmap_respects_ua_filter(self):
        from app.export_manager import render_plot_pixmap
        r = line_renderer()
        r.transfer_plot.resize(640, 480)
        _render_transfer(r, _grid_points())
        base = render_plot_pixmap(r.transfer_plot).toImage()
        again = render_plot_pixmap(r.transfer_plot).toImage()
        # Determinism first — without it the diff assert below would be
        # vacuously satisfiable by render noise.
        assert base == again
        r.set_transfer_ua_visibility([150.0], r.ua_cluster_thr)
        filtered = render_plot_pixmap(r.transfer_plot).toImage()
        assert filtered != base, (
            "hidden Ua slices leaked into the exported pixmap — "
            "PDF WYSIWYG assumption broken")


# ======================================================================
# 6. PlotManager: combo refresh, presets, custom switch
# ======================================================================


def _make_manager(qapp):
    from PySide6.QtWidgets import QComboBox

    from app.checkable_combo import CheckableComboBox

    r = line_renderer()
    ua_combo = CheckableComboBox(placeholder="Ua")
    view_combo = QComboBox()
    for mode in (TRANSFER_VIEW_ALL, TRANSFER_VIEW_DATASHEET,
                 TRANSFER_VIEW_LOADLINE, TRANSFER_VIEW_CUSTOM):
        view_combo.addItem(mode, userData=mode)
    view_combo.setCurrentIndex(view_combo.findData(TRANSFER_VIEW_DATASHEET))
    # Mock keeps the real spinbox read interface (value() → float).
    panel = SimpleNamespace(ub_spin=SimpleNamespace(value=lambda: 220.0))
    w = {
        "transfer_ua_combo": ua_combo,
        "transfer_view_combo": view_combo,
        "amp_control_panel": panel,
    }
    return PlotManager(r, w), ua_combo, view_combo


@pytest.mark.usefixtures("qapp")
class TestPlotManagerPresets:

    def test_choke_point_refresh_fills_ua_combo(self, qapp):
        """refresh_ug2_combos is the single data-change choke point — it
        must refresh the Ua combo too (dropped call fails here)."""
        pm, ua_combo, _view = _make_manager(qapp)
        pm.refresh_ug2_combos(_grid_points())
        assert ua_combo.all_values() == UA_GRID

    def test_datasheet_default_checks_subset(self, qapp):
        pm, ua_combo, _view = _make_manager(qapp)
        pm.lists.refresh_anodes(_grid_points(
            ua_vals=[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0,
                     90.0, 100.0]))
        assert ua_combo.checked_values() == [10.0, 30.0, 50.0, 80.0, 100.0]

    def test_loadline_preset_uses_panel_ub(self, qapp):
        pm, ua_combo, view = _make_manager(qapp)
        view.setCurrentIndex(view.findData(TRANSFER_VIEW_LOADLINE))
        pm.lists.refresh_anodes(_grid_points())  # ub=220 → [150, 220, 300]
        assert ua_combo.checked_values() == [150.0, 220.0, 300.0]

    def test_all_preset_checks_everything(self, qapp):
        pm, ua_combo, view = _make_manager(qapp)
        view.setCurrentIndex(view.findData(TRANSFER_VIEW_ALL))
        pm.lists.refresh_anodes(_grid_points())
        assert ua_combo.checked_values() == UA_GRID

    def test_custom_preset_preserves_user_checks(self, qapp):
        pm, ua_combo, view = _make_manager(qapp)
        pm.lists.refresh_anodes(_grid_points())
        ua_combo.set_checked_values([90.0])
        view.setCurrentIndex(view.findData(TRANSFER_VIEW_CUSTOM))
        pm.lists.apply_the_view()
        assert ua_combo.checked_values() == [90.0]

    def test_data_refresh_in_custom_mode_resets_to_all(self, qapp):
        """Documented semantics (twin of the Ug2 filter): a DATA refresh
        rebuilds the list all-checked even in Custom — stale manual
        checks are meaningless on a possibly different Ua grid. Preset
        re-application (previous test) is the path that preserves."""
        pm, ua_combo, view = _make_manager(qapp)
        pm.lists.refresh_anodes(_grid_points())
        ua_combo.set_checked_values([90.0])
        view.setCurrentIndex(view.findData(TRANSFER_VIEW_CUSTOM))
        pm.lists.refresh_anodes(_grid_points())  # new data arrives
        assert ua_combo.checked_values() == UA_GRID
        assert view.currentData() == TRANSFER_VIEW_CUSTOM  # label intact

    def test_manual_toggle_switches_view_to_custom_and_applies(self, qapp):
        pm, ua_combo, view = _make_manager(qapp)
        pm.lists.refresh_anodes(_grid_points())
        applied = []
        pm.renderer.set_transfer_ua_visibility = (
            lambda checked, thr: applied.append(list(checked)))
        pm.on_ua_display_changed()
        assert view.currentData() == TRANSFER_VIEW_CUSTOM
        assert applied, "visibility not pushed to renderer"

    def test_view_change_applies_preset_and_visibility(self, qapp):
        pm, ua_combo, view = _make_manager(qapp)
        pm.lists.refresh_anodes(_grid_points())
        applied = []
        pm.renderer.set_transfer_ua_visibility = (
            lambda checked, thr: applied.append(sorted(checked)))
        view.setCurrentIndex(view.findData(TRANSFER_VIEW_LOADLINE))
        pm.on_transfer_view_changed()
        assert applied and applied[-1] == [150.0, 220.0, 300.0]

    def test_registry_modes_all_apply_without_error(self, qapp):
        """Completeness from the source of truth: every registry mode
        applies; non-Custom modes give a non-empty value subset."""
        pm, ua_combo, view = _make_manager(qapp)
        pm.lists.refresh_anodes(_grid_points())
        for mode in sorted(TRANSFER_VIEW_MODES):
            idx = view.findData(mode)
            assert idx >= 0, f"view combo is missing mode {mode!r}"
            view.setCurrentIndex(idx)
            pm.lists.apply_the_view()
            checked = ua_combo.checked_values()
            assert set(checked) <= set(UA_GRID)
            if mode != TRANSFER_VIEW_CUSTOM:
                assert checked, mode

    def test_visibility_uses_ua_threshold_not_ug2(self, qapp):
        """Argument-swap discriminator: at default thresholds ua==ug2
        (2.0 V) the swap is invisible, so pin with DIFFERENT thresholds.
        Combo values are cluster averages (offset from store nominals by
        1.5 V here) — only the Ua threshold keeps them matched."""

        from PySide6.QtWidgets import QComboBox

        from app.checkable_combo import CheckableComboBox
        from app.plotting import PlotRenderer

        r = PlotRenderer(
            plot=pg.PlotWidget(),
            contour_plot=pg.PlotWidget(),
            contour_image=pg.ImageItem(),
            transfer_plot=pg.PlotWidget(),
            curves_plot=pg.PlotWidget(),
            ua_cluster_thr=5.0,
            ug2_cluster_thr=0.5,
        )
        r.track_sids = set()
        ua_combo = CheckableComboBox(placeholder="Ua")
        view_combo = QComboBox()
        view_combo.addItem(TRANSFER_VIEW_ALL, userData=TRANSFER_VIEW_ALL)
        pm = PlotManager(r, {"transfer_ua_combo": ua_combo,
                             "transfer_view_combo": view_combo})
        # Ua 100/103 cluster (thr 5) → store nominal 100.0, combo avg 101.5.
        pts = _grid_points(ua_vals=[100.0, 103.0, 250.0])
        _render_transfer(r, pts)
        pm.lists.refresh_anodes(pts)
        pm._apply_ua_visibility()  # everything checked → all visible
        for nom, items in r.on_transfer.by_anode.items():
            for item in items:
                assert item.isVisible(), (
                    f"slice {nom} hidden — wrong cluster threshold "
                    f"passed to set_transfer_ua_visibility")

    def test_transfer_render_passes_panel_ub(self, qapp):
        """Call-site spy: _render_transfer must forward the panel Ub as
        ub_ref (unit behaviour of render_transfer alone can't prove it)."""
        pm, _ua, _view = _make_manager(qapp)
        pm.w["plot_line_width"] = SimpleNamespace(value=lambda: 2.0)
        got = {}

        def spy(points, series, **kw):
            got.update(kw)

        pm.renderer.render_transfer = spy
        pm._render_transfer(_grid_points())
        assert got.get("ub_ref") == 220.0


# ======================================================================
# 7. MainWindow wiring (dropped connect / dropped re-apply fail here)
# ======================================================================


class TestMainWindowWiring:

    def test_view_combo_enumerates_registry(self, window):
        modes = {window.transfer_view_combo.itemData(i)
                 for i in range(window.transfer_view_combo.count())}
        assert modes == set(TRANSFER_VIEW_MODES)
        assert window.transfer_view_combo.currentData() == \
            TRANSFER_VIEW_DATASHEET

    def test_ua_checkbox_toggle_reaches_renderer(self, window):
        """Dropped selectionChanged connect → this fails."""
        from PySide6.QtCore import Qt
        pm = window.plot_mgr
        pm.points = _grid_points()
        pm.refresh_ug2_combos(pm.points)
        applied = []
        pm.renderer.set_transfer_ua_visibility = (
            lambda checked, thr: applied.append(list(checked)))
        combo = window.transfer_ua_combo
        item = combo._model.item(0)
        new_state = (Qt.CheckState.Unchecked
                     if item.checkState() == Qt.CheckState.Checked
                     else Qt.CheckState.Checked)
        item.setCheckState(new_state)
        assert applied, "combo toggle did not reach the renderer"
        assert window.transfer_view_combo.currentData() == \
            TRANSFER_VIEW_CUSTOM

    def test_view_combo_change_reaches_preset(self, window):
        # >5 slices so Datasheet (default) ≠ All — with 5 the presets
        # coincide and a dropped connect would be invisible.
        wide = [20.0, 50.0, 90.0, 120.0, 150.0, 190.0, 220.0, 260.0,
                300.0, 340.0]
        pm = window.plot_mgr
        pm.points = _grid_points(ua_vals=wide)
        pm.refresh_ug2_combos(pm.points)
        assert len(window.transfer_ua_combo.checked_values()) == \
            DATASHEET_UA_SLICES
        window.transfer_view_combo.setCurrentIndex(
            window.transfer_view_combo.findData(TRANSFER_VIEW_ALL))
        assert window.transfer_ua_combo.checked_values() == wide

    def test_render_all_reapplies_ua_filter(self, window):
        """Dropped _apply_ua_visibility in render_all → stale visibility
        after a re-render → this fails."""
        pm = window.plot_mgr
        r = pm.renderer
        r.set_transfer_ua_visibility([150.0], r.ua_cluster_thr)     # asked of older data
        pm.points = _grid_points()
        pm.refresh_ug2_combos(pm.points)
        window.transfer_ua_combo.set_checked_values([90.0, 300.0])
        pm.render_all()
        assert _slices_in_sight(r) == [90.0, 300.0]

    def test_transfer_tab_controls_have_tooltips(self, window):
        tip = window.transfer_view_combo.toolTip()
        assert tip and not tip.startswith("tip.")


# ======================================================================
# 8. Only the ticked slices are drawn
# ======================================================================

# More slices than the preset of a datasheet leaves.
WIDE_UA_GRID = [20.0, 50.0, 90.0, 120.0, 150.0, 190.0, 220.0, 260.0, 300.0, 340.0]


def _slices_in_sight(r):
    """The anode voltages of the slices that are seen, each of them whole."""
    seen = {ua: {item.isVisible() for item in items} for ua, items in r.on_transfer.by_anode.items()}
    assert all(len(states) == 1 for states in seen.values()), seen
    return sorted(ua for ua, states in seen.items() if states == {True})


def _what_is_seen(r):
    """The curves of the Transfer plot with their looks, their labels, the
    legend and what the marker reads."""
    def look(item):
        pen = item.opts["pen"]
        return (pen.color().getRgb(), pen.style().value, pen.widthF(), item.opts["symbol"],
                str(item.opts["symbolSize"]))

    lines = [item for item in r.transfer_plot.listDataItems() if item.isVisible()]
    legend = r.transfer_plot.getPlotItem().legend
    return {
        "curves": sorted((tuple(item.xData), tuple(item.yData), look(item))
                         for item in lines if item.xData is not None and len(item.xData)),
        "labels": sorted((text.textItem.toPlainText(), text.pos().x(), text.pos().y(),
                          text.color.getRgb())
                         for text in r.on_transfer.labels.shown()),
        "legend": [] if legend is None else [
            (label.text, look(sample.item), sample.isVisible()) for sample, label in legend.items],
        "read": sorted((curve.label, tuple(curve.x), tuple(curve.y))
                       for curve in r.on_transfer.marker._curves),
    }


@pytest.mark.usefixtures("qapp")
class TestOnlyTheTickedSlicesAreDrawn:

    @pytest.mark.parametrize("families", [True, False])
    @pytest.mark.parametrize("ticked", [[90.0], [50.0, 220.0], [340.0], []])
    @pytest.mark.parametrize("tubes", [
        pytest.param([dict(ug2_vals=(200.0,))], id="one screen level"),
        pytest.param([dict(ug2_vals=(150.0, 250.0))], id="two levels"),
        pytest.param([dict(ug2_vals=(150.0, 250.0)), dict(ug2_vals=(200.0,), series_id=1)],
                     id="two tubes"),
        # ... of which one was not measured where the other one is shown
        pytest.param([dict(), dict(ua_vals=[340.0, 400.0, 460.0], series_id=1)],
                     id="two tubes on two grids"),
    ])
    def test_the_plot_looks_as_one_drawn_whole(self, tubes, ticked, families):
        points = [p for tube in tubes for p in _grid_points(**{"ua_vals": WIDE_UA_GRID, **tube})]
        whole, asked = line_renderer(), line_renderer()
        for r, ua_values in ((whole, None), (asked, ticked)):
            r.render_transfer(points, SeriesShown(labels={0: "one", 1: "two"}, families=families), ub_ref=220.0,
                              ua_values=ua_values)
            r.set_transfer_ua_visibility(ticked, r.ua_cluster_thr)
        assert _what_is_seen(asked) == _what_is_seen(whole)
        assert bool(_what_is_seen(asked)["curves"]) is bool(ticked)
        assert sorted(asked.on_transfer.by_anode) == ticked == _slices_in_sight(whole)

    def test_a_slice_is_the_one_ticked_though_read_a_volt_aside(self):
        """The list holds the voltages of every tube, the drawing slices those
        in sight: where another tube was read higher, the two are apart."""
        r = line_renderer()
        both = _grid_points() + [dict(p, ua=p["ua"] + 1.0) for p in _grid_points(series_id=1)]
        listed = r.ua_slice_levels(both, set())
        assert set(listed).isdisjoint(UA_GRID)
        r.render_transfer(_grid_points(), ua_values=listed[:2])
        assert sorted(r.on_transfer.by_anode) == UA_GRID[:2]

    def test_a_plot_with_nothing_ticked_does_not_say_there_is_nothing(self):
        r = line_renderer()
        r.render_transfer(_grid_points(), ua_values=[])
        assert _label_texts(r) == []


class TestAScanLeftAloneBesideAnotherGrid:

    def test_it_has_the_slices_of_the_list(self, window):
        """Taken at 24, 64 ... 264 V beside a lamp taken every 10 V: few of its
        own voltages are ticked, or none, and the plot was as good as empty."""
        window.transfer_view_combo.setCurrentIndex(window.transfer_view_combo.findData(TRANSFER_VIEW_DATASHEET))
        pm = window.plot_mgr
        own = [24.0 + 40.0 * step for step in range(7)]
        scan = _grid_points(ua_vals=own)
        pm.points = scan + _grid_points(ua_vals=[10.0 * step for step in range(1, 31)], series_id=1)
        pm.series_labels = {1: "another"}
        pm.refresh_ug2_combos(pm.points)
        pm.refresh_lamp_combos()
        pm.render_all()
        ticked = window.transfer_ua_combo.checked_values()
        assert _slices_in_sight(pm.renderer) == ticked
        window.lamp_display_combo.set_checked_values([0])
        pm.render_line_plots()
        seen = _slices_in_sight(pm.renderer)
        assert seen == [ua for ua in ticked if own[0] <= ua <= own[-1]]
        assert len([ua for ua in seen if ua not in own]) >= 2


class TestTheSlicesTakenByTheSupply:
    """Set from 250 V to 120, the stage left the plot with the slices around
    250, one of them marked as the nearest to the supply."""

    @pytest.fixture
    def shown(self, window):
        window.transfer_view_combo.setCurrentIndex(window.transfer_view_combo.findData(TRANSFER_VIEW_LOADLINE))
        window.curves_y_combo.setCurrentText("Ia")
        window.curves_x_combo.setCurrentText("Ug2")
        window.amp_control_panel.ub_spin.setValue(250.0)
        pm = window.plot_mgr
        pm.points = _grid_points(ua_vals=WIDE_UA_GRID, ug2_vals=(150.0, 200.0, 250.0))
        pm.refresh_ug2_combos(pm.points)
        pm.render_all()
        return pm

    @staticmethod
    def _taken(pm):
        """The slices in sight, the one marked, the title of the curves along Ug2."""
        near = t("plot.Ua_near_ub")
        return (_slices_in_sight(pm.renderer), {said for said in _label_texts(pm.renderer) if near in said},
                pm.renderer.curves_plot.getPlotItem().titleLabel.text)

    def test_follow_it_once_it_is_left_alone(self, window, shown):
        by_250 = self._taken(shown)
        window.amp_control_panel.ub_spin.setValue(120.0)
        assert self._taken(shown) == by_250             # (the next figure may be on its way)
        wait_for(lambda: self._taken(shown) != by_250)
        slices, (marked,), title = self._taken(shown)
        near = min(WIDE_UA_GRID, key=lambda ua: abs(ua - 120.0))
        assert near in slices and max(slices) < min(by_250[0])
        assert f"{near:.0f}" in marked and f"{near:.0f}" in title

    def test_a_supply_nearest_to_the_same_slice_draws_nothing(self, window, shown, monkeypatch):
        monkeypatch.setattr(shown, "_draw", lambda *tabs: pytest.fail("nothing has changed"))
        window.amp_control_panel.ub_spin.setValue(251.0)
        shown._follow_the_supply()


class TestASliceTickedLaterIsDrawnThen:

    @pytest.fixture
    def drawn(self, window, monkeypatch):
        """The plots of a pentode at two screen levels in the window; what is
        drawn of them from now on."""
        pm = window.plot_mgr
        pm.points = _grid_points(ua_vals=WIDE_UA_GRID, ug2_vals=(150.0, 250.0))
        pm.refresh_ug2_combos(pm.points)
        pm.render_all()
        said = []
        for name in ("render_curves", "render_transfer"):
            was = getattr(pm.renderer, name)
            monkeypatch.setattr(pm.renderer, name, lambda *a, _name=name, _was=was, **k: (
                said.append(_name), _was(*a, **k)))
        return said

    def _tick(self, window, ua, on):
        from PySide6.QtCore import Qt
        combo = window.transfer_ua_combo
        combo._model.item(combo.all_values().index(ua)).setCheckState(
            Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)

    def test_the_view_of_a_datasheet_draws_its_slices(self, window, drawn):
        r = window.plot_mgr.renderer
        five = window.transfer_ua_combo.checked_values()
        assert len(five) == DATASHEET_UA_SLICES
        assert sorted(r.on_transfer.by_anode) == five == _slices_in_sight(r)

    def test_a_slice_hidden_and_shown_again_is_not_drawn_anew(self, window, drawn):
        r = window.plot_mgr.renderer
        five = window.transfer_ua_combo.checked_values()
        self._tick(window, five[1], False)
        assert _slices_in_sight(r) == [ua for ua in five if ua != five[1]]
        self._tick(window, five[1], True)
        assert _slices_in_sight(r) == five and drawn == []

    def test_one_that_was_not_there_is(self, window, drawn):
        """... with a screen level hidden before still hidden."""
        r = window.plot_mgr.renderer
        five = window.transfer_ua_combo.checked_values()
        window.ug2_display_combo.set_checked_values([150.0])
        window.plot_mgr.on_ug2_display_changed()
        other = next(ua for ua in WIDE_UA_GRID if ua not in five)
        self._tick(window, other, True)
        assert drawn == ["render_transfer"]
        assert sorted(r.on_transfer.by_anode) == sorted([*five, other])
        for level, items in r.on_transfer.by_screen.items():
            assert {item.isVisible() for item in items} == {level == 150.0}, level

    def test_but_not_with_the_2d_plot(self, window, drawn):
        """In the middle of a scan the list has slices the Transfer plot is to
        have at its end: a limit put on the 2D plot drew them before."""
        pm = window.plot_mgr
        pm.points = [*pm.points, *_grid_points(ua_vals=[380.0, 420.0], ug2_vals=(150.0, 250.0))]
        pm.refresh_ug2_combos(pm.points)
        assert set(window.transfer_ua_combo.checked_values()) - set(pm.renderer.on_transfer.by_anode)
        pm.render_2d_only()
        pm.render_2d_and_pa()
        assert drawn == []

    def test_all_of_them_are_when_all_are_asked_for(self, window, drawn):
        window.transfer_view_combo.setCurrentIndex(
            window.transfer_view_combo.findData(TRANSFER_VIEW_ALL))
        assert drawn == ["render_transfer"]
        assert _slices_in_sight(window.plot_mgr.renderer) == WIDE_UA_GRID
