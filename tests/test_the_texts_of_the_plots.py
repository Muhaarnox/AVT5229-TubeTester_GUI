"""The words of the main plots, in every language the program speaks.

The name of a series without a label of its own, the label of the points sent
from the Manual tab and the note of a held marker were English in all of them,
and so was the volt of the curve labels beside a legend that said it in
Russian. Two tooltips told of what the program no longer does, and those of the
File menu were written and never shown.
"""
from __future__ import annotations

from typing import Dict, List

import pytest

from app.clear_dialog import ClearSeriesDialog
from app.main_window import MainWindow
from i18n_setup import available_locales, locale_override, t, translator_for
from lm19.curve_data import CURVE_IA, CURVE_UA, CURVE_UG1
from lm19.label_formats import MINUS_SIGN
from lm19.plot_look import LABEL_DETAIL_UNIT, PlotLook
from tests._plots import plot_manager

# ── module local constants ──
LOCALES = sorted(available_locales())
SHOWN_SID, UNNAMED_SID = 1, 4
UG1_LEVELS_V = (-6.0, -4.0)


def _points(sid: int) -> List[Dict]:
    """A small triode, two curves."""
    return [{"ua": float(ua), "ug1": ug1, "ug2": 0.0, "ig2": 0.0, "series_id": sid,
             "ia": 0.8 * max(0.0, ua / 17.0 + ug1) ** 1.5}
            for ug1 in UG1_LEVELS_V for ua in range(50, 251, 50)]


@pytest.mark.parametrize("locale", LOCALES)
class TestEveryWordIsOfTheLanguage:

    def test_the_names_of_the_series_in_the_lists_and_in_the_dialog_of_clearing(
            self, locale: str, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        asked: List[str] = []

        def exec_(dialog: ClearSeriesDialog) -> int:
            asked.extend(box.text() for box, _sid in dialog._checks)
            return ClearSeriesDialog.DialogCode.Rejected

        monkeypatch.setattr(ClearSeriesDialog, "exec", exec_)
        plots = window.plot_mgr
        with locale_override(locale):
            plots.points = _points(0) + _points(UNNAMED_SID)
            window._on_manual_add_to_main_plot([dict(p) for p in _points(0)[:3]])
            names = [t("plot.Current_scan"), t("plot.Series_without_a_name", number=UNNAMED_SID),
                     t("manual.Series_name", count=3)]
            combo = window.lamp_calc_combo
            assert [combo.itemText(row) for row in range(combo.count())] == names
            shown = window.lamp_display_combo._model
            assert [shown.item(row).text() for row in range(shown.rowCount())] == names
            window._clear_all_plots()
        assert [text.split("  (")[0] for text in asked] == names
        of_the_program = translator_for("en")
        if locale != "en":
            assert names[0] != of_the_program("plot.Current_scan")
            assert names[2] != of_the_program("manual.Series_name", count=3)

    def test_the_volt_of_a_curve_label(self, locale: str, window: MainWindow) -> None:
        """An English "V" stood on the curves under a legend in Russian."""
        renderer = window.plot_renderer
        renderer.apply_look(PlotLook(label_detail=LABEL_DETAIL_UNIT))
        with locale_override(locale):
            window._on_compare_show_main_plot(
                _points(SHOWN_SID), {SHOWN_SID: "run"}, {}, {SHOWN_SID: True})
            written = {label.toPlainText() for label in renderer.on_2d.labels._labels}
            assert written == {f"−{-ug1:g} {t('common.V')}" for ug1 in UG1_LEVELS_V}
            # ... and the window where it is chosen gives the same example
            assert f"−4 {t('common.V')}" in t("plot.View_detail_unit")
            assert f"−4 {t('common.V')}" in t("plot.View_detail_named")

    def test_the_note_of_a_held_marker(self, locale: str, window: MainWindow) -> None:
        window._on_compare_show_main_plot(
            _points(SHOWN_SID), {SHOWN_SID: "run"}, {}, {SHOWN_SID: True})
        marker = window.plot_renderer.on_2d.marker
        with locale_override(locale):
            marker._locked, marker._current_curve_idx = True, 0
            curve = marker._curves[0]
            marker._show_at(float(curve.x[2]), float(curve.y[2]), curve)
            assert t("plot.Marker_held") in marker.mark.tooltip.text()
        assert "locked" not in marker.mark.tooltip.text()

    def test_the_colours_of_transfer_are_told_by_the_switch_that_sets_them(
            self, locale: str) -> None:
        """It said the colour of several tubes was the tube; in one of the two
        modes it is, in the other a colour is a screen voltage."""
        with locale_override(locale):
            said = t("tip.Tab_Transfer")
            assert t("plot.Ug2_as_color") in said and t("plot.Ug2_as_series") in said
            assert t("plot.Ug2_mode").rstrip(":") in said


class TestACurveIsCalledByWhatWasSet:

    def test_on_every_plot(self, window: MainWindow) -> None:
        """The tester reads -8 V as -8.06: "-8.1" beside "-6" and "-10"."""
        read = {-10.0: (-10.03, -10.04), -8.0: (-8.06, -8.07), -6.0: (-6.04, -6.05)}
        window.curves_y_combo.setCurrentText(CURVE_IA)
        window.curves_x_combo.setCurrentText(CURVE_UA)
        window._on_compare_show_main_plot(
            [{"ua": float(ua), "ug1": read[ug1][turn % 2], "ug2": 0.0, "ig2": 0.0,
              "ia": 0.8 * max(0.0, ua / 17.0 + ug1) ** 1.5, "series_id": SHOWN_SID}
             for ug1 in read for turn, ua in enumerate(range(50, 251, 50))],
            {SHOWN_SID: "run"}, {}, {SHOWN_SID: True})
        renderer = window.plot_renderer
        expected = {f"{MINUS_SIGN}{-ug1:g}" for ug1 in read}
        for layout in (renderer.on_2d.labels, renderer.on_curves.labels):
            assert {label.toPlainText() for label in layout._labels} == expected
        # ... and the marker says the same
        assert {float(curve.extra[CURVE_UG1][0]) for curve in renderer.on_2d.marker._curves} == set(read)


class TestATooltipIsShown:

    def test_a_menu_that_has_them_written_shows_them(self, window: MainWindow) -> None:
        """A menu keeps the tooltips of its lines to itself until told."""
        with_tooltips = 0
        # (the wrappers of the actions live as long as the walk)
        for action in window.menuBar().actions():
            menu = action.menu()
            # (a line without a tooltip of its own gives its text for one)
            written = [line for line in menu.actions()
                       if line.toolTip() != line.text().replace("&", "").rstrip(".")]
            with_tooltips += len(written)
            assert menu.toolTipsVisible() or not written, action.text()
        assert with_tooltips > 4


def test_the_series_are_named_without_a_window(qapp: object) -> None:
    """The name an analysis or a document takes is that of the lists."""
    manager = plot_manager(points=_points(0) + _points(UNNAMED_SID))
    assert manager.series_list() == {
        0: t("plot.Current_scan"),
        UNNAMED_SID: t("plot.Series_without_a_name", number=UNNAMED_SID)}
    assert [source["n_points"] for source in manager.series_sources()] == [10, 10]
    assert manager.series_name(0) == ""
