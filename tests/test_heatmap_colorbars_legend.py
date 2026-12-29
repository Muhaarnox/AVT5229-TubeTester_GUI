"""Heatmap colorbars + lock-scale + Compare legend semantics.

Pins:
  1.  Every heatmap render creates/updates its ColorBarItem and the bar
      levels EQUAL the image levels (the maps had no value scale at
      all — readings lived only in hover tooltips).
  2.  Lock scale: levels captured on lock survive a re-render with
      DIFFERENT data (autoLevels would re-stretch); unlock returns to
      auto on the next render. Non-degenerate: the two datasets have
      visibly different maxima.
  3.  Colormap change reaches the bars (update_heatmap_colorbars_cmap)
      AND the 2D Ug2 colorbar (its gradient used to stay on the scheme
      it was created with while the curves were already recolored).
  4.  Compare legend: one entry per LAMP with the lamp's color (solid),
      Ug2 levels as NEUTRAL-GRAY styled entries; no Ug2 entry painted
      with a lamp color (the old conflated legend). Duplicate
      measurement names get numbered suffixes instead of hiding the
      second color; triode entries are listed without Ug2 rows.
  5.  MainWindow wiring: the lock checkbox and the colormap combo
      actually reach the renderer (call-site != function).
"""

from __future__ import annotations

from typing import Dict, List

import pytest

from lm19.curve_data import CURVE_IA
from lm19.plot_style import COLOR_ZONE
from tests._plots import curves_on, triode_renderer

pytestmark = [pytest.mark.smoke_ui]

UA_VALS = [50.0, 100.0, 150.0, 200.0, 250.0, 300.0]
UG1_VALS = [-1.0, -2.0, -3.0, -4.0]


# ── Module local helpers ──

def _points(ia_scale: float = 1.0, ug1_gain: float = 1.0) -> List[Dict]:
    """Synthetic grid. ia_scale multiplies Ia uniformly (moves contour/
    Gm/Rp/Pa levels but leaves mu = Gm*Rp EXACTLY invariant); ug1_gain
    changes the Ug1 sensitivity (mu = gain*ua/(5+gain*ug1)) — required
    to discriminate mu-map level mutations."""
    pts = []
    for ug1 in UG1_VALS:
        for ua in UA_VALS:
            ia = max(0.05, ia_scale * (5.0 + ug1_gain * ug1) * ua / 40.0)
            pts.append({"ua": ua, "ug1": ug1, "ia": ia, "ug2": 0.0,
                        "ig2": 0.0, "series_id": 0})
    return pts


def _render_all_maps(r, pts):
    r.render_contour(pts, None)
    r.render_gm_rp(pts)
    r.render_pa_map(pts)


def _keys(r) -> tuple:
    """Heatmap keys derived from the SOURCE OF TRUTH enumeration — a
    hand-written shadow list would silently exclude a 6th map from the
    bar/lock/cmap pins."""
    return tuple(r.maps)


# ======================================================================
# 1. Bars exist and mirror image levels
# ======================================================================


@pytest.mark.usefixtures("qapp")
class TestColorbars:

    def test_every_map_gets_a_bar_with_image_levels(self):
        r = triode_renderer()
        _render_all_maps(r, _points())
        for key in _keys(r):
            bar = r.maps[key].bar
            assert bar is not None, f"no colorbar for {key!r}"
            image = r.maps[key].image
            lo, hi = image.getLevels()
            blo, bhi = bar.levels()
            assert (blo, bhi) == pytest.approx((lo, hi)), key

    def test_first_render_levels_match_data_range(self):
        """Absolute pin: a values-clobber at bar creation (explicit
        values=(a,b) makes ColorBarItem force ITS levels onto the
        image) keeps bar==image equality true while every first render
        is visually saturated — only the absolute range catches it."""
        r = triode_renderer()
        pts = _points()
        _render_all_maps(r, pts)
        lo, hi = r.maps[CURVE_IA].image.getLevels()
        ias = [p["ia"] for p in pts]
        assert lo == pytest.approx(min(ias))
        assert hi == pytest.approx(max(ias))

    def test_blank_render_hides_bars_data_render_reshows(self):
        """A value scale next to an emptied map would keep claiming
        the previous scan's range."""
        r = triode_renderer()
        _render_all_maps(r, _points())
        for key in _keys(r):
            assert r.maps[key].bar.isVisible(), key
        _render_all_maps(r, [])
        for key in _keys(r):
            assert not r.maps[key].bar.isVisible(), key
        _render_all_maps(r, _points())
        for key in _keys(r):
            assert r.maps[key].bar.isVisible(), key

    def test_rerender_updates_bar_levels(self):
        """autoLevels re-stretch must be REFLECTED by the bar — a stale
        bar would silently lie about the mapping."""
        r = triode_renderer()
        _render_all_maps(r, _points(ia_scale=1.0))
        lo1, hi1 = r.maps[CURVE_IA].bar.levels()
        _render_all_maps(r, _points(ia_scale=3.0))
        lo2, hi2 = r.maps[CURVE_IA].bar.levels()
        assert hi2 > hi1 * 2.0, (hi1, hi2)

    def test_bar_created_once_no_leak(self):
        r = triode_renderer()
        made = set()
        for _ in range(3):
            _render_all_maps(r, _points())
            made |= {id(heat_map.bar) for heat_map in r.maps.values()}
        assert len(made) == len(_keys(r))

    def test_cmap_change_reaches_bars(self):
        import pyqtgraph as pg
        r = triode_renderer()
        _render_all_maps(r, _points())
        new_cmap = pg.colormap.get("plasma")
        r.update_heatmap_colorbars_cmap(new_cmap)
        assert r.style.cmap is new_cmap
        # the bar of every map follows (colorMap() getter on modern pg)
        for key in _keys(r):
            assert r.maps[key].bar.colorMap() is new_cmap, key

    def test_cmap_change_reaches_ug2_colorbar_2d(self):
        """The 2D Ug2 colorbar is created once; without the explicit
        update its gradient kept the OLD scheme while curves were
        recolored — a lying legend."""
        import pyqtgraph as pg
        r = triode_renderer()
        r.on_2d.show_scale((100.0, 250.0))
        new_cmap = pg.colormap.get("plasma")
        assert r.on_2d.scale.colorMap() is not new_cmap  # non-degenerate
        r.update_heatmap_colorbars_cmap(new_cmap)
        assert r.on_2d.scale.colorMap() is new_cmap


# ======================================================================
# 2. Lock scale
# ======================================================================


@pytest.mark.usefixtures("qapp")
class TestLockScale:

    def test_lock_survives_rerender_with_different_data(self):
        r = triode_renderer()
        _render_all_maps(r, _points(ia_scale=1.0))
        locked_levels = {k: tuple(r.maps[k].image.getLevels())
                        for k in _keys(r)}
        r.set_heatmap_scale_locked(True)
        # 3x hotter AND different Ug1 sensitivity: uniform scaling
        # alone leaves mu = Gm*Rp invariant, so a dropped level-apply
        # at the mu call-site would be invisible (degenerate data).
        _render_all_maps(r, _points(ia_scale=3.0, ug1_gain=0.5))
        for key in _keys(r):
            image = r.maps[key].image
            assert tuple(image.getLevels()) == pytest.approx(
                locked_levels[key]), f"{key}: lock did not hold"
            # ...and the bar shows the LOCKED mapping, not the new max.
            assert tuple(r.maps[key].bar.levels()) == pytest.approx(
                locked_levels[key]), key

    def test_cmap_change_preserves_levels_under_lock(self):
        """setColorMap re-asserts the bar's stored values onto its
        linked image (_update_items) — locked levels must survive a
        colormap swap on every map."""
        import pyqtgraph as pg
        r = triode_renderer()
        _render_all_maps(r, _points(ia_scale=1.0))
        r.set_heatmap_scale_locked(True)
        _render_all_maps(r, _points(ia_scale=3.0, ug1_gain=0.5))
        locked = {k: tuple(r.maps[k].image.getLevels())
                  for k in _keys(r)}
        r.update_heatmap_colorbars_cmap(pg.colormap.get("plasma"))
        for key in _keys(r):
            assert tuple(r.maps[key].image.getLevels()) == \
                pytest.approx(locked[key]), key

    def test_relock_after_unlock_captures_fresh_levels(self):
        """Unlock must CLEAR the capture: after lock->unlock->maps
        emptied->lock, the next render captures ITS OWN levels — a
        kept dict would resurrect the first lock's scale."""
        r = triode_renderer()
        _render_all_maps(r, _points(ia_scale=1.0))
        a_hi = r.maps[CURVE_IA].image.getLevels()[1]
        r.set_heatmap_scale_locked(True)
        r.set_heatmap_scale_locked(False)
        _render_all_maps(r, [])                       # maps emptied
        r.set_heatmap_scale_locked(True)              # nothing to capture
        _render_all_maps(r, _points(ia_scale=3.0))    # capture-on-render
        fresh = tuple(r.maps[CURVE_IA].image.getLevels())
        assert fresh[1] > a_hi * 2.0, "stale first-lock capture applied"
        _render_all_maps(r, _points(ia_scale=1.0))    # ...and it locks
        assert tuple(r.maps[CURVE_IA].image.getLevels()) == \
            pytest.approx(fresh)

    def test_unlock_returns_to_autolevels(self):
        r = triode_renderer()
        _render_all_maps(r, _points(ia_scale=1.0))
        r.set_heatmap_scale_locked(True)
        _render_all_maps(r, _points(ia_scale=3.0))
        _lo, held = r.maps[CURVE_IA].image.getLevels()
        r.set_heatmap_scale_locked(False)
        _render_all_maps(r, _points(ia_scale=3.0))
        _lo, hi = r.maps[CURVE_IA].image.getLevels()
        # auto again: the top level follows the tripled data, the held one
        # stood at the data of the lock
        assert hi == pytest.approx(3.0 * held, rel=0.1), (hi, held)
        # ...and the next data too: a lock taken up again by the render
        # after the unlock would hold the tripled top
        _render_all_maps(r, _points(ia_scale=2.0))
        _lo, hi = r.maps[CURVE_IA].image.getLevels()
        assert hi == pytest.approx(2.0 * held, rel=0.1), (hi, held)

    def test_lock_with_empty_map_captures_on_first_render(self):
        """Enable the lock BEFORE any data: the first render captures
        its own levels instead of crashing or staying unlocked."""
        r = triode_renderer()
        r.set_heatmap_scale_locked(True)
        _render_all_maps(r, _points(ia_scale=1.0))
        first = tuple(r.maps[CURVE_IA].image.getLevels())
        _render_all_maps(r, _points(ia_scale=3.0))
        assert tuple(
            r.maps[CURVE_IA].image.getLevels()) == pytest.approx(
            first)


# ======================================================================
# 4. Compare legend semantics
# ======================================================================


def _entry(name: str, lamp_id: str, ug2_vals, triode=False,
           track=False) -> Dict:
    from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE
    pts = []
    if track:
        for ug1 in (-2.0, -4.0):
            for ua in (100.0, 200.0, 300.0):
                pts.append({"ua": ua, "ug1": ug1,
                            "ia": (5.0 + ug1) * ua / 50.0,
                            "ug2": ua + 30.0})
    else:
        for ug2 in ug2_vals:
            for ug1 in (-2.0, -4.0):
                for ua in (100.0, 200.0, 300.0):
                    pts.append({"ua": ua, "ug1": ug1,
                                "ia": (5.0 + ug1) * ua / 50.0,
                                "ug2": ug2})
    data: Dict = {"topology": TOPOLOGY_TRIODE if triode
                  else TOPOLOGY_PENTODE}
    if track:
        data["scan"] = {"ug2_track_ua": True}
    return {"name": name, "lamp_id": lamp_id, "lamp_type": "EL84",
            "timestamp": "2026-07-18T00:00:00",
            "points": pts,
            "data": data}


@pytest.mark.usefixtures("qapp")
class TestCompareLegend:

    def _tab_with_two_lamps(self):
        from PySide6.QtCore import Qt

        from app.compare_tab import CompareTab
        tab = CompareTab()
        tab.rows.entries = [
            _entry("Lamp A", "A1", (150.0, 250.0)),
            _entry("Lamp B", "B2", (150.0, 250.0)),
        ]
        tab.rows.render()
        for row in range(tab.table.rowCount()):
            tab.table.item(row, 0).setCheckState(Qt.CheckState.Checked)
        tab._draw()
        return tab

    @staticmethod
    def _legend_entries(tab):
        """[(label_text, pen), ...] from the pyqtgraph legend."""
        import pyqtgraph as pg
        out = []
        for sample, label in tab.curves.legend.items:
            item = sample.item
            pen = pg.mkPen(item.opts.get("pen"))
            out.append((label.text, pen))
        return out

    def test_lamps_listed_with_their_colors(self):
        import pyqtgraph as pg
        tab = self._tab_with_two_lamps()
        entries = self._legend_entries(tab)
        labels = [txt for txt, _ in entries]
        # a line names the lamp: its type and its ID
        assert "EL84 A1" in labels and "EL84 B2" in labels
        # Lamp entries are solid and use two DIFFERENT colors.
        from PySide6.QtCore import Qt
        lamp_pens = [pen for txt, pen in entries
                     if txt in ("EL84 A1", "EL84 B2")]
        assert all(p.style() == Qt.PenStyle.SolidLine for p in lamp_pens)
        assert lamp_pens[0].color().name() != lamp_pens[1].color().name()
        # Each label carries THAT lamp's table color — "different
        # colors" alone would not catch a swapped/shifted pairing.
        from app.compare_table import _COL_COLOR
        pens = {txt: pen for txt, pen in entries}
        for row, label in ((0, "EL84 A1"), (1, "EL84 B2")):
            table_color = pg.mkColor(
                tab.table.item(row, _COL_COLOR).text()).name()
            assert pens[label].color().name() == table_color, label

    def test_ug2_entries_neutral_gray_with_styles(self):
        import pyqtgraph as pg
        from PySide6.QtCore import Qt
        tab = self._tab_with_two_lamps()
        entries = self._legend_entries(tab)
        gray = pg.mkColor(COLOR_ZONE).name()
        ug2_entries = [(txt, pen) for txt, pen in entries
                       if "Ug2" in txt]
        assert len(ug2_entries) == 2                      # 150 and 250
        # Neutral gray — NOT any lamp color (the old conflated legend).
        assert all(pen.color().name() == gray for _, pen in ug2_entries)
        # Distinct line styles mirror the plot styling.
        styles = {pen.style() for _, pen in ug2_entries}
        assert len(styles) == 2
        assert Qt.PenStyle.SolidLine in styles            # first level

    def test_legend_stays_attached_across_replots(self):
        """Any second replot (checkbox toggle, Ug2 filter change) must
        keep the legend IN THE SCENE. pyqtgraph's addLegend() returns
        the existing (detached) legend object without re-parenting, so
        a remove/addLegend cycle makes the legend invisible in the live
        app while its .items list still looks populated to tests."""
        tab = self._tab_with_two_lamps()
        for _ in range(2):                       # 2nd and 3rd replots
            tab._draw()
            legend = tab.curves.legend
            assert legend.scene() is not None
            assert legend.parentItem() is not None
            labels = [txt for txt, _ in self._legend_entries(tab)]
            assert "EL84 A1" in labels and "EL84 B2" in labels

    def test_duplicate_names_keep_both_colors(self):
        """Two runs sharing a measurement name: hiding the duplicate
        would leave the second plot color unnamed in the legend."""
        from PySide6.QtCore import Qt

        from app.compare_tab import CompareTab
        tab = CompareTab()
        tab.rows.entries = [
            _entry("Twin", "A1", (150.0,)),
            _entry("Twin", "A1", (150.0,)),
        ]
        tab.rows.render()
        for row in range(tab.table.rowCount()):
            tab.table.item(row, 0).setCheckState(Qt.CheckState.Checked)
        tab._draw()
        entries = self._legend_entries(tab)
        labels = [txt for txt, _ in entries]
        # one lamp, one name: the lamp, the name and the turn
        first, second = "EL84 A1 \u00b7 Twin", "EL84 A1 \u00b7 Twin (2)"
        assert first in labels and second in labels
        pens = {txt: pen for txt, pen in entries}
        assert pens[first].color().name() != \
            pens[second].color().name()
        # Boundary twin of the `len(ug2_sorted) > 1` gate: with a
        # SINGLE Ug2 level there is nothing to disambiguate — no gray
        # Ug2 rows may appear (>= 1 mutation dies here).
        assert not any("Ug2" in txt for txt, _ in entries)

    def test_cluster_offset_lamp_keeps_curves_and_styles(self):
        """Lamp B measured 1.5 V above lamp A's Ug2 setpoints (inside
        the 2.0 V cluster threshold): B's per-entry nominals must map
        onto the GLOBAL cluster levels. The old per-entry membership
        test silently dropped every B curve (lying legend) and the
        style lookup fell back to solid, diverging from the gray
        Ug2 legend rows."""
        import pyqtgraph as pg
        from PySide6.QtCore import Qt

        from app.compare_tab import CompareTab
        from app.compare_table import _COL_COLOR
        tab = CompareTab()
        tab.rows.entries = [
            _entry("Lamp A", "A1", (150.0, 250.0)),
            _entry("Lamp B", "B2", (151.5, 251.5)),
        ]
        tab.rows.render()
        for row in range(tab.table.rowCount()):
            tab.table.item(row, 0).setCheckState(Qt.CheckState.Checked)
        tab._draw()

        def curves_of(color_hex: str) -> list:
            want = pg.mkColor(color_hex).name()
            return [curve for curve in curves_on(tab.curves.plot)
                    if pg.mkPen(curve.opts.get("pen")).color().name() == want]

        a_curves = curves_of(tab.table.item(0, _COL_COLOR).text())
        b_curves = curves_of(tab.table.item(1, _COL_COLOR).text())
        assert len(a_curves) == 4                 # 2 Ug1 x 2 Ug2
        assert len(b_curves) == 4, "offset lamp's curves were dropped"
        # Styles come from the GLOBAL style map (Solid for 150-level,
        # Dash for 250-level) — not the solid-only fallback of an
        # unmapped per-entry nominal.
        def styles(curves: list) -> set:
            pens = [pg.mkPen(item.opts.get("pen")) for item in curves]
            return {(pen.style(), *pen.dashPattern()) for pen in pens}

        assert styles(b_curves) == styles(a_curves) and len(styles(b_curves)) == 2
        assert Qt.PenStyle.SolidLine in {style for style, *_dashes in styles(b_curves)}

    def test_triode_entries_listed_without_ug2_rows(self):
        """Twin of the pentode path: triode lamps get legend entries
        too, and no Ug2 rows appear (nothing to disambiguate)."""
        from PySide6.QtCore import Qt

        from app.compare_tab import CompareTab
        tab = CompareTab()
        tab.rows.entries = [
            _entry("Tri A", "A1", (0.0,), triode=True),
            _entry("Tri B", "B2", (0.0,), triode=True),
        ]
        tab.rows.render()
        for row in range(tab.table.rowCount()):
            tab.table.item(row, 0).setCheckState(Qt.CheckState.Checked)
        tab._draw()
        entries = self._legend_entries(tab)
        labels = [txt for txt, _ in entries]
        assert "EL84 A1" in labels and "EL84 B2" in labels
        assert not any("Ug2" in txt for txt in labels)

    def test_track_entries_get_lamp_legend_rows(self):
        """Track-mode twin of the legend builder: ug2-track lamps are
        listed too, and their varying Ug2 spawns no Ug2 rows."""
        from PySide6.QtCore import Qt

        from app.compare_tab import CompareTab
        tab = CompareTab()
        tab.rows.entries = [
            _entry("Trk A", "A1", (), track=True),
            _entry("Trk B", "B2", (), track=True),
        ]
        tab.rows.render()
        for row in range(tab.table.rowCount()):
            tab.table.item(row, 0).setCheckState(Qt.CheckState.Checked)
        tab._draw()
        labels = [txt for txt, _ in self._legend_entries(tab)]
        assert "EL84 A1" in labels and "EL84 B2" in labels
        assert not any("Ug2" in txt for txt in labels)

    def test_unchecked_ug2_level_absent_from_legend(self):
        """The gray Ug2 rows honor the filter panel: a level whose
        curves are filtered out must not be advertised as a style."""
        tab = self._tab_with_two_lamps()        # levels 150/250 checked
        tab.curves.levels.checked[250.0] = False
        tab._draw()
        entries = self._legend_entries(tab)
        ug2_rows = [txt for txt, _ in entries if "Ug2" in txt]
        assert len(ug2_rows) == 1
        assert "150" in ug2_rows[0] and "250" not in ug2_rows[0]


# ======================================================================
# 5. MainWindow wiring (dropped connect / dropped forward fail here)
# ======================================================================


class TestMainWindowHeatmapWiring:

    def test_lock_checkbox_drives_renderer_and_rerenders_on_unlock(
            self, window):
        r = window.plot_renderer
        assert not any(heat_map.locked for heat_map in r.maps.values())
        window.heatmap_lock_cb.setChecked(True)
        assert all(heat_map.locked for heat_map in r.maps.values())
        calls: list = []
        window.plot_mgr.render_slice_plots = lambda: calls.append(1)
        window.heatmap_lock_cb.setChecked(False)
        assert not any(heat_map.locked for heat_map in r.maps.values())
        # Unlock re-renders so the scale is honest immediately.
        assert calls == [1]

    def test_cmap_combo_reaches_renderer_and_bars(self, window):
        combo = window.heatmap_cmap_combo
        current = combo.currentText()
        target = next(combo.itemText(i) for i in range(combo.count())
                      if combo.itemText(i) != current)
        seen: list = []
        orig = window.plot_renderer.update_heatmap_colorbars_cmap
        window.plot_renderer.update_heatmap_colorbars_cmap = (
            lambda cmap: (seen.append(cmap), orig(cmap))[0])
        combo.setCurrentText(target)
        assert len(seen) == 1
        # The forwarded object must be an actual ColorMap — comparing
        # only `renderer.style.cmap is seen[0]` is self-referential and lets
        # a swapped argument (e.g. the LUT ndarray computed in the same
        # handler) pass the spy.
        import pyqtgraph as pg
        assert isinstance(seen[0], pg.ColorMap)
        # The forward actually ran: renderer.style.cmap switched.
        assert window.plot_renderer.style.cmap is seen[0]
