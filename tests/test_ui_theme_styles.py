"""Pins for the style helpers and font factories in ``app/ui_theme.py``
and their call sites.

Why these exist: colour/font values already live in the theme modules;
the helpers keep the stylesheet COMPOSITION there too, so a call site
cannot drift back to an inline copy (the plot tooltip used to be three
byte-identical strings in three modules).

Pins (discriminating-pin checklist):
- helper contracts (colour is embedded, nothing else leaks in);
- call sites use the helper: the widget's live ``styleSheet()`` equals
  the helper output — an inline copy with one changed token fails;
- the plot-tooltip helper carries EVERY plot_style tooltip token
  (mutation: dropped token → pin fails).
"""

from __future__ import annotations

from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestHelpers:

    def test_text_color_style_sets_only_color(self) -> None:
        from app.ui_theme import text_color_style
        assert text_color_style("#123456") == "color: #123456;"

    def test_swatch_stylesheet_sets_only_background(self) -> None:
        from app.ui_theme import swatch_stylesheet
        assert swatch_stylesheet("#abcdef") == "background-color: #abcdef;"

    def test_plot_tooltip_stylesheet_carries_every_token(self) -> None:
        from app.ui_theme import plot_tooltip_stylesheet
        from lm19.plot_style import (
            COLOR_TOOLTIP_BG, COLOR_TOOLTIP_BORDER, COLOR_TOOLTIP_TEXT,
            TOOLTIP_FONT_PX)
        css = plot_tooltip_stylesheet()
        assert f"background-color: {COLOR_TOOLTIP_BG};" in css
        assert f"border: 1px solid {COLOR_TOOLTIP_BORDER};" in css
        assert f"font-size: {TOOLTIP_FONT_PX}px;" in css
        assert f"color: {COLOR_TOOLTIP_TEXT};" in css


class TestTooltipCallSites:
    """All three viewport tooltips come from ONE helper."""

    def test_curve_marker_tooltip(self, qapp) -> None:
        import pyqtgraph as pg
        from app.curve_marker import CurveMarker
        from app.ui_theme import plot_tooltip_stylesheet
        marker = CurveMarker(pg.PlotWidget())
        assert marker.mark.tooltip.styleSheet() == plot_tooltip_stylesheet()

    def test_heatmap_marker_tooltip(self, qapp) -> None:
        import pyqtgraph as pg
        from app.heatmap_marker import HeatmapMarker
        from app.ui_theme import plot_tooltip_stylesheet
        marker = HeatmapMarker(pg.PlotWidget(), "Z", "unit", ".1f")
        assert marker.mark.tooltip.styleSheet() == plot_tooltip_stylesheet()

    def test_amplifier_tab_tooltips(self, qapp) -> None:
        from app.amplifier_tab import AmplifierTab
        from app.ui_theme import plot_tooltip_stylesheet
        tab = AmplifierTab()
        for tip in (tab.thd_pout_plot.readout, tab.hd_ra_plot.readout, tab.pareto_plot.readout):
            assert tip.styleSheet() == plot_tooltip_stylesheet()


class TestFontFactories:
    """QFont construction lives in ui_theme only — sizes from plot_style /
    ui_theme constants, weight per role."""

    def test_every_font_names_a_family(self, qapp) -> None:
        """Without one Windows gives the raster MS Sans Serif, and the names
        of the Polish and Russian labels of the plots came out as marks."""
        import app.ui_theme as ui_theme
        made = {name: factory(10) if name == "plot_text_font" else factory()
                for name, factory in vars(ui_theme).items()
                if callable(factory) and name.endswith("_font")}
        assert len(made) >= 8 and "plot_label_font" in made
        families = {name: font.family() for name, font in made.items()
                    if name != "socket_label_font"}     # (that of the application)
        assert set(families.values()) == {ui_theme.UI_FONT_FAMILY}, families

    def test_app_font(self, qapp) -> None:
        from app.ui_theme import UI_FONT_FAMILY, UI_FONT_SIZE_PT, app_font
        f = app_font()
        assert (f.family(), f.pointSize()) == (UI_FONT_FAMILY, UI_FONT_SIZE_PT)

    def test_socket_label_font(self, qapp) -> None:
        from app.ui_theme import SOCKET_LABEL_FONT_PT, socket_label_font
        f = socket_label_font()
        assert (f.pointSize(), f.bold()) == (SOCKET_LABEL_FONT_PT, True)

    def test_plot_label_font_is_bold(self, qapp) -> None:
        from app.ui_theme import plot_label_font
        from lm19.plot_style import PLOT_LABEL_FONT_PT
        f = plot_label_font()
        assert (f.pointSize(), f.bold()) == (PLOT_LABEL_FONT_PT, True)

    def test_isect_and_trend_fonts_are_regular(self, qapp) -> None:
        from app.ui_theme import isect_label_font, trend_label_font
        from lm19.plot_style import ISECT_LABEL_FONT_PT, TREND_LABEL_FONT_PT
        assert (isect_label_font().pointSize(), isect_label_font().bold()) == (
            ISECT_LABEL_FONT_PT, False)
        assert (trend_label_font().pointSize(), trend_label_font().bold()) == (
            TREND_LABEL_FONT_PT, False)

    def test_no_qfont_construction_outside_theme(self) -> None:
        """Static pin: ``QFont(`` is called only in app/ui_theme.py (and
        app/report.py, whose PDF fonts are a separate paper design)."""
        offenders = []
        for p in sorted((PROJECT_ROOT / "app").rglob("*.py")):
            rel = p.relative_to(PROJECT_ROOT).as_posix()
            if rel in ("app/ui_theme.py", "app/report.py"):
                continue
            for ln, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                if "QFont(" in line:
                    offenders.append(f"{rel}:{ln}: {line.strip()}")
        assert not offenders, "\n".join(offenders)

    def test_socket_label_uses_factory(self, qapp) -> None:
        from app.lamp_panel import LampPanel
        from app.ui_theme import socket_label_font
        panel = LampPanel()
        f = panel.socket_label.font()
        ref = socket_label_font()
        assert (f.pointSize(), f.bold()) == (ref.pointSize(), ref.bold())


class TestNamedStyleCallSites:

    def test_lamp_panel_socket_label(self, qapp) -> None:
        from app.lamp_panel import LampPanel
        from app.ui_theme import COLOR_LIGHT_BLUE, text_color_style
        panel = LampPanel()
        assert panel.socket_label.styleSheet() == text_color_style(COLOR_LIGHT_BLUE)

    @pytest.mark.parametrize("curve, other", [("ia", "ig2"), ("ig2", "ia")])
    def test_manual_tab_swatches_follow_picked_colour(
            self, qapp, monkeypatch: pytest.MonkeyPatch, curve: str, other: str) -> None:
        """The colour chosen for a line stands on its button, in its pen and
        on its axis, and the other line keeps its own; a dialog closed without
        a choice changes nothing."""
        from PySide6.QtGui import QColor
        import app.manual_chart as manual_chart
        from app.ui_theme import COLOR_IA, COLOR_IG2, COLOR_LIGHT_BLUE, swatch_stylesheet
        chart = manual_chart.CurrentsChart()
        lines = {"ia": chart.ia, "ig2": chart.ig2}
        axes = {"ia": chart.plot.getAxis("left"), "ig2": chart.plot.getAxis("right")}

        def click(chosen: QColor) -> None:
            monkeypatch.setattr(manual_chart.QColorDialog, "getColor", lambda *_asked: chosen)
            lines[curve].color_btn.click()

        def stands(name: str, colour: str) -> bool:
            return (lines[name].color_btn.styleSheet() == swatch_stylesheet(colour)
                    and lines[name].curve.opts["pen"].color().name() == colour
                    and axes[name].labelStyle["color"] == colour)

        own = {"ia": QColor(COLOR_IA).name(), "ig2": QColor(COLOR_IG2).name()}
        click(QColor())
        assert stands(curve, own[curve]) and stands(other, own[other])
        picked = QColor(COLOR_LIGHT_BLUE).name()
        click(QColor(picked))
        assert stands(curve, picked) and stands(other, own[other])
