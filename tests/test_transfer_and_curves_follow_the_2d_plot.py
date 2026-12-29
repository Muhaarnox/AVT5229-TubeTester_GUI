"""Transfer and Curves are read by the rules of the 2D plot.

On the 2D plot the colour of a curve is its screen voltage (the colour
mode) or its tube (the family mode). Transfer and Curves coloured the
screen levels with the colours of the palette whatever the mode — one
quantity drawn two ways on one page of a report — named every level in
the legend once per tube, and labelled every curve in full, the labels
piled on one another.

Now both follow the Ug2 mode switch of the 2D plot, name the tubes in
the legend, label a curve with the bare number of what it is a curve of
and keep the labels apart.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set

import pyqtgraph as pg
import pytest

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

from app.plotting import PlotRenderer
from app.plotting.curve_labels import (
    _FIRST_RANK,
    LabelAsk,
    choose_labels,
    labelled_title,
)
from app.plotting.line_plot import SeriesShown
from i18n_setup import t
from app.plotting.legend import screens_text
from lm19.label_formats import PARTS_SEPARATOR, curve_end_label, format_label
from lm19.plot_style import (
    COLOR_LEGEND_NEUTRAL,
    SERIES_PALETTE,
    label_ink,
    level_shades,
    tube_colors,
)
from tests._plots import Drawings, asked_labels, checked, draw_families, lines_of, plot_manager, texts_on

# ── module local constants ──
UG1_LEVELS_V = (-8.0, -6.0, -4.0)
UA_STEPS_V = (100.0, 150.0, 200.0, 250.0)
SCREENS_A_V = (150.0, 200.0, 250.0)
SCREENS_B_V = (200.0, 300.0)
TUBE_A, TUBE_B = 1, 2
COLOR_A, COLOR_B = "#aa3377", "#228833"
COLORS = {TUBE_A: COLOR_A, TUBE_B: COLOR_B}
LABELS = {TUBE_A: "tube A", TUBE_B: "tube B"}
SEP = chr(0xB7)
PLOTS = [("Ug1", True), ("Ua", False)]


def _pentode(sid: int, screens=SCREENS_A_V, gain: float = 1.0) -> List[Dict]:
    return [{"ua": ua, "ug1": ug1, "ug2": screen, "series_id": sid,
             "ia": gain * (20.0 + ug1 * 2.0 + screen / 25.0 + ua / 100.0)}
            for screen in screens for ug1 in UG1_LEVELS_V
            for ua in UA_STEPS_V]


def _triode(sid: int, gain: float = 1.0) -> List[Dict]:
    return [{"ua": ua, "ug1": ug1, "ug2": 0.0, "series_id": sid,
             "ia": gain * max(0.2, ua / 5.0 + ug1 * 4.0)}
            for ug1 in UG1_LEVELS_V for ua in UA_STEPS_V]


def _draw(renderer: PlotRenderer, points: List[Dict], x_param: str,
          transfer: bool, *, families: bool,
          track: Optional[Set[int]] = None,
          colors: Optional[Dict[int, str]] = None,
          ub: Optional[float] = None, quantity: str = "Ia", **more) -> pg.PlotWidget:
    return draw_families(renderer, points, SeriesShown(
        labels=LABELS, following=track or set(), colors=COLORS if colors is None else colors, families=families, **more),
        transfer=transfer, quantity=quantity, along=x_param, ub_ref=ub)


def _curves(plot: pg.PlotWidget) -> List:
    return [item for item in plot.listDataItems()
            if item.getData()[0] is not None and len(item.getData()[0])]


def _curve_colors(plot: pg.PlotWidget) -> Set[str]:
    return {item.opts["pen"].color().name() for item in _curves(plot)}


def _legend(plot: pg.PlotWidget) -> List:
    """``(plain text, plot item)`` of the legend lines."""
    legend = plot.getPlotItem().legend
    if legend is None:
        return []
    import html
    import re
    return [(html.unescape(re.sub(r"<[^>]+>", "", label.text)), sample.item)
            for sample, label in legend.items]


def _bar(renderer: PlotRenderer, plot: pg.PlotWidget):
    """The colour scale shown beside a plot; ``None`` — none is."""
    held = lines_of(renderer, plot).scale
    return held if held is not None and held.isVisible() else None


def _map(renderer: PlotRenderer, screen: float, low: float,
         high: float) -> str:
    return renderer.style.cmap.map((screen - low) / (high - low),
                             mode="qcolor").name()


def _labels(renderer: PlotRenderer, plot: pg.PlotWidget) -> List:
    return lines_of(renderer, plot).labels.shown()


# ── the colour of a tube ──────────────────────────────────────────────

class TestTheColourOfATube:

    PALETTE = ("#aa1111", "#bb2222", "#cc3333")

    def test_a_series_takes_the_colour_given_with_it(self) -> None:
        assert tube_colors([1, 2], {1: "#aa0000", 2: "#00aa00"},
                           self.PALETTE) == {1: "#aa0000", 2: "#00aa00"}

    def test_or_its_turn_of_the_palette(self) -> None:
        # the turn is counted among the series beside the scan
        assert tube_colors([5, 0, 3], None, self.PALETTE) == {
            3: self.PALETTE[0], 5: self.PALETTE[1], 0: self.PALETTE[2]}

    def test_the_turns_go_round(self) -> None:
        colors = tube_colors([1, 2, 3, 4], None, self.PALETTE)
        assert colors[4] == colors[1] == self.PALETTE[0]

    def test_the_scan_takes_the_first_colour_nobody_holds(self) -> None:
        given = {1: self.PALETTE[0].upper(), 2: self.PALETTE[2]}
        assert tube_colors([0, 1, 2], given, self.PALETTE)[0] == (
            self.PALETTE[1])

    def test_the_scan_takes_the_colour_given_with_it(self) -> None:
        assert tube_colors([0, 1], {0: "#abcdef"}, self.PALETTE)[0] == (
            "#abcdef")

    def test_a_scan_with_every_colour_taken_takes_the_first(self) -> None:
        given = dict(enumerate(self.PALETTE, start=1))
        assert tube_colors([0, 1, 2, 3], given, self.PALETTE)[0] == (
            self.PALETTE[0])

    def test_the_default_palette_is_that_of_the_series(self) -> None:
        assert tube_colors([1], None) == {1: SERIES_PALETTE[0]}


# ── which labels are made ─────────────────────────────────────────────

def _ask(sid: int, text: str, level: Optional[float], height: float,
         naming: Optional[str] = None, first: bool = False) -> LabelAsk:
    return LabelAsk(sid, text, level, (200.0, height), "#000000",
                    naming_text=naming, first=first)


class TestWhichLabelsAreMade:

    def test_every_curve_has_its_own(self) -> None:
        """... the curves of one voltage of two tubes among them, that look alike
        where the colour is the level: one label at the higher of the two left the
        lower tube without any, and beside its ends stood those of the other."""
        asks = [_ask(TUBE_A, "175", 250.0, 10.0), _ask(TUBE_B, "175", 250.2, 12.0),
                _ask(TUBE_B, "175", 200.0, 9.0), _ask(TUBE_B, "100", 250.0, 8.0)]
        chosen = choose_labels(asks)
        assert [c.ask for c in chosen] == asks
        assert [(c.text, c.names_level, c.rank) for c in chosen] == [
            ("175", False, 10.0), ("175", False, 12.0), ("175", False, 9.0), ("100", False, 8.0)]

    def test_the_top_curve_of_a_level_names_it_where_asked(self) -> None:
        asks = [_ask(TUBE_A, "-6", 250.0, 10.0, "-6 / 250"),
                _ask(TUBE_A, "-4", 250.0, 14.0, "-4 / 250"),
                _ask(TUBE_A, "-4", 200.0, 12.0, "-4 / 200"),
                _ask(TUBE_B, "-4", 250.0, 11.0, "-4 / 250")]
        chosen = choose_labels(asks)
        assert [(c.text, c.names_level) for c in chosen] == [
            ("-6", False), ("-4 / 250", True), ("-4 / 200", True),
            ("-4 / 250", True)]
        # the label that names a level chooses its place first
        assert [c.rank for c in chosen] == [
            10.0, 14.0 + _FIRST_RANK, 12.0 + _FIRST_RANK,
            11.0 + _FIRST_RANK]

    def test_no_level_is_named_where_the_plot_does_not_ask(self) -> None:
        asks = [_ask(TUBE_A, "175", 250.0, 10.0),
                _ask(TUBE_A, "100", 250.0, 14.0)]
        assert [(c.text, c.names_level) for c in choose_labels(asks)] == [
            ("175", False), ("100", False)]

    def test_a_curve_without_a_level_names_none(self) -> None:
        (chosen,) = choose_labels(
            [_ask(TUBE_A, "-4", None, 10.0, "never")])
        assert (chosen.text, chosen.names_level) == ("-4", False)

    def test_an_edge_curve_chooses_first(self) -> None:
        edge, inner = (_ask(TUBE_A, "300", None, 5.0, first=True),
                       _ask(TUBE_A, "175", None, 9.0))
        ranks = {c.ask.text: c.rank for c in choose_labels([edge, inner])}
        assert ranks == {"300": 5.0 + _FIRST_RANK, "175": 9.0}


# ── the colours ───────────────────────────────────────────────────────

@pytest.mark.parametrize("x_param, transfer", PLOTS)
class TestTheColourMode:

    def test_a_curve_is_coloured_by_its_screen_on_one_scale(
            self, renderer: PlotRenderer, x_param: str,
            transfer: bool) -> None:
        plot = _draw(renderer, _pentode(TUBE_A)
                     + _pentode(TUBE_B, SCREENS_B_V, gain=0.9),
                     x_param, transfer, families=False)
        low, high = 150.0, 300.0
        assert _curve_colors(plot) == {
            _map(renderer, screen, low, high)
            for screen in set(SCREENS_A_V) | set(SCREENS_B_V)}
        bar = _bar(renderer, plot)
        assert bar is not None and tuple(bar.levels()) == (low, high)

    def test_the_scale_spans_what_is_drawn_now(
            self, renderer: PlotRenderer, x_param: str,
            transfer: bool) -> None:
        _draw(renderer, _pentode(0), x_param, transfer, families=False)
        plot = _draw(renderer, _pentode(TUBE_A)
                     + _pentode(TUBE_B, SCREENS_B_V), x_param, transfer,
                     families=False)
        assert tuple(_bar(renderer, plot).levels()) == (150.0, 300.0)

    def test_several_tubes_at_one_screen_are_named_by_it(
            self, renderer: PlotRenderer, x_param: str,
            transfer: bool) -> None:
        """As on the 2D plot: the colour is the screen voltage, the
        tubes are told by their lines. A scale of one voltage has no
        figure on it: the legend says it."""
        plot = _draw(renderer, _pentode(TUBE_A, screens=(250.0,))
                     + _pentode(TUBE_B, screens=(250.0,), gain=0.9),
                     x_param, transfer, families=False)
        assert _bar(renderer, plot) is None
        assert _curve_colors(plot) == {
            renderer.style.cmap.map(0.0, mode="qcolor").name()}
        assert [text for text, _item in _legend(plot)] == [
            f"{LABELS[sid]}{PARTS_SEPARATOR}{screens_text([250.0])}"
            for sid in (TUBE_A, TUBE_B)]

    def test_a_level_of_no_curve_has_no_line_in_the_legend(
            self, renderer: PlotRenderer, x_param: str, transfer: bool) -> None:
        """A scan ended with the first point of its last screen level: the
        legend had a colour no curve was drawn in."""
        *whole, last = SCREENS_A_V
        points = [p for p in _pentode(0) if p["ug2"] != last]
        points.append(next(p for p in _pentode(0) if p["ug2"] == last))
        plot = _draw(renderer, points, x_param, transfer, families=True)
        assert [text for text, _item in _legend(plot)] == [screens_text([level]) for level in whole]

    def test_the_legend_holds_the_tubes_alone(
            self, renderer: PlotRenderer, x_param: str,
            transfer: bool) -> None:
        plot = _draw(renderer, _pentode(TUBE_A) + _pentode(TUBE_B, gain=0.9),
                     x_param, transfer, families=False)
        lines = _legend(plot)
        assert [text for text, _item in lines] == [
            LABELS[TUBE_A], LABELS[TUBE_B]]
        # the colours are screen voltages: the line of a tube is neutral
        for _text, item in lines:
            assert item.opts["pen"].color().name() == COLOR_LEGEND_NEUTRAL
            assert item.legend_shades is None

    def test_tubes_without_a_screen_keep_their_colours(
            self, renderer: PlotRenderer, x_param: str,
            transfer: bool) -> None:
        plot = _draw(renderer, _triode(TUBE_A) + _triode(TUBE_B, gain=0.9),
                     x_param, transfer, families=False,
                     track={TUBE_A, TUBE_B})
        assert _curve_colors(plot) == {COLOR_A, COLOR_B}
        assert _bar(renderer, plot) is None
        assert [item.opts["pen"].color().name()
                for _text, item in _legend(plot)] == [COLOR_A, COLOR_B]
        # no screen level to hide their curves and labels by
        store = (renderer.on_transfer.by_screen if transfer
                 else renderer.on_curves.by_screen)
        assert store == {}

    def test_a_tube_without_a_screen_beside_one_with(
            self, renderer: PlotRenderer, x_param: str,
            transfer: bool) -> None:
        plot = _draw(renderer, _pentode(TUBE_A) + _triode(TUBE_B),
                     x_param, transfer, families=False, track={TUBE_B})
        low, high = min(SCREENS_A_V), max(SCREENS_A_V)
        assert _curve_colors(plot) == {COLOR_B} | {
            _map(renderer, screen, low, high) for screen in SCREENS_A_V}
        assert [item.opts["pen"].color().name()
                for _text, item in _legend(plot)] == [
            COLOR_LEGEND_NEUTRAL, COLOR_B]

    def test_one_series_with_several_screens_gets_the_scale_too(
            self, renderer: PlotRenderer, x_param: str,
            transfer: bool) -> None:
        plot = _draw(renderer, _pentode(0), x_param, transfer,
                     families=False)
        low, high = min(SCREENS_A_V), max(SCREENS_A_V)
        assert _curve_colors(plot) == {
            _map(renderer, screen, low, high) for screen in SCREENS_A_V}
        assert _bar(renderer, plot) is not None
        assert _legend(plot) == []

    def test_one_series_at_one_screen_keeps_a_colour_per_curve(
            self, renderer: PlotRenderer, x_param: str,
            transfer: bool) -> None:
        """A scale would have nothing to tell apart."""
        plot = _draw(renderer, _pentode(0, screens=(250.0,)), x_param,
                     transfer, families=False)
        steps = UA_STEPS_V if x_param == "Ug1" else UG1_LEVELS_V
        assert _curve_colors(plot) == set(renderer.style.palette[:len(steps)])
        assert _bar(renderer, plot) is None

    def test_the_scale_goes_when_the_next_drawing_has_no_use_for_it(
            self, renderer: PlotRenderer, x_param: str,
            transfer: bool) -> None:
        _draw(renderer, _pentode(0), x_param, transfer, families=False)
        plot = _draw(renderer, _pentode(0), x_param, transfer, families=True)
        assert _bar(renderer, plot) is None
        plot = _draw(renderer, _pentode(0), x_param, transfer, families=False)
        assert _bar(renderer, plot) is not None
        plot = _draw(renderer, [], x_param, transfer, families=False)
        assert _bar(renderer, plot) is None
        # ... and an emptied plot shows no labels of what was on it
        assert _labels(renderer, plot) == []


@pytest.mark.parametrize("x_param, transfer", PLOTS)
class TestTheFamilyMode:

    def test_a_tube_is_a_colour_and_its_levels_are_its_shades(
            self, renderer: PlotRenderer, x_param: str,
            transfer: bool) -> None:
        plot = _draw(renderer, _pentode(TUBE_A)
                     + _pentode(TUBE_B, SCREENS_B_V, gain=0.9),
                     x_param, transfer, families=True)
        assert _curve_colors(plot) == (
            set(level_shades(COLOR_A, len(SCREENS_A_V)))
            | set(level_shades(COLOR_B, len(SCREENS_B_V))))
        assert _bar(renderer, plot) is None

    def test_the_legend_line_of_a_tube_shows_its_shades_and_levels(
            self, renderer: PlotRenderer, x_param: str,
            transfer: bool) -> None:
        plot = _draw(renderer, _pentode(TUBE_A)
                     + _pentode(TUBE_B, SCREENS_B_V, gain=0.9),
                     x_param, transfer, families=True)
        lines = _legend(plot)
        for (text, item), sid, screens, color in zip(
                lines, (TUBE_A, TUBE_B), (SCREENS_A_V, SCREENS_B_V),
                (COLOR_A, COLOR_B)):
            levels = t("plot.Legend_screen_levels", levels=" / ".join(
                f"{screen:.0f}" for screen in screens))
            assert text == f"{LABELS[sid]} {SEP} {levels}"
            assert item.opts["pen"].color().name() == color
            assert item.legend_shades == level_shades(color, len(screens))
        # a line per tube, told apart by their styles as well
        assert [item.opts["pen"].style() for _text, item in lines] == [
            Qt.PenStyle.SolidLine, Qt.PenStyle.DashLine]

    def test_the_colours_of_the_tubes_are_those_of_the_2d_plot(
            self, renderer: PlotRenderer, x_param: str,
            transfer: bool) -> None:
        """Without colours given: the turns of the palette, the scan
        the first colour nobody holds."""
        plot = _draw(renderer, _triode(0) + _triode(TUBE_B, gain=0.9),
                     x_param, transfer, families=True, track={0, TUBE_B},
                     colors={})
        assert _curve_colors(plot) == set(
            tube_colors([0, TUBE_B], None, renderer.style.palette).values())
        assert tube_colors([0, TUBE_B], None, renderer.style.palette)[0] != (
            tube_colors([0, TUBE_B], None, renderer.style.palette)[TUBE_B])

    def test_one_series_keeps_the_palette_and_names_its_levels(
            self, renderer: PlotRenderer, x_param: str,
            transfer: bool) -> None:
        plot = _draw(renderer, _pentode(0), x_param, transfer, families=True)
        assert _curve_colors(plot) == set(
            renderer.style.palette[:len(SCREENS_A_V)])
        assert len(_legend(plot)) == len(SCREENS_A_V)
        assert _bar(renderer, plot) is None

    @pytest.mark.parametrize("quantity", ["Ia", "Gm"])
    def test_a_level_is_named_in_the_line_its_curves_have(
            self, renderer: PlotRenderer, x_param: str, transfer: bool,
            quantity: str) -> None:
        """A series alone that is not the scan has the line style chosen for it:
        the legend named its levels by a solid line."""
        plot = _draw(renderer, _pentode(TUBE_A), x_param, transfer, families=True,
                     quantity=quantity, pen_style=1)
        drawn = {item.opts["pen"].style() for item in _curves(plot)}
        assert len(drawn) == 1 and drawn != {Qt.PenStyle.SolidLine}
        assert {item.opts["pen"].style() for _text, item in _legend(plot)} == drawn


class TestTheScaleFollowsTheColourMap:

    def test_a_new_map_recolours_the_scales_of_both_plots(
            self, renderer: PlotRenderer) -> None:
        for x_param, transfer in PLOTS:
            _draw(renderer, _pentode(0), x_param, transfer, families=False)
        other = pg.colormap.get("plasma")
        renderer.update_heatmap_colorbars_cmap(other)
        for plot in (renderer.transfer_plot, renderer.curves_plot):
            assert _bar(renderer, plot).colorMap() is other


# ── the labels ────────────────────────────────────────────────────────

class TestTheLabels:

    def test_a_slice_of_the_transfer_plot_reads_its_anode_voltage(
            self, renderer: PlotRenderer) -> None:
        plot = _draw(renderer, _pentode(0), "Ug1", True, families=False)
        labels = asked_labels(renderer.transfer_plot)
        assert sorted(lb.text for lb in labels) == sorted(
            format_label("ua_value", ua) for ua in UA_STEPS_V
            for _screen in SCREENS_A_V)
        assert plot.getPlotItem().titleLabel.text == labelled_title(
            t("plot.Ia_vs_Ug1"), t("plot.Ua_V"))

    def test_a_curve_of_the_curves_plot_reads_its_grid_voltage(
            self, renderer: PlotRenderer) -> None:
        plot = _draw(renderer, _pentode(0), "Ua", False, families=False)
        assert sorted(lb.text
                      for lb in asked_labels(renderer.curves_plot)) == sorted(
            curve_end_label(ug1) for ug1 in UG1_LEVELS_V
            for _screen in SCREENS_A_V)
        assert plot.getPlotItem().titleLabel.text == labelled_title(
            t("plot.Curves_title"), t("plot.Ug1_V"))

    def test_curves_along_ug1_on_the_curves_plot_read_ua(
            self, renderer: PlotRenderer) -> None:
        plot = _draw(renderer, _pentode(0), "Ug1", False, families=False)
        assert plot.getPlotItem().titleLabel.text == labelled_title(
            t("plot.Curves_title"), t("plot.Ua_V"))
        assert len(asked_labels(renderer.curves_plot)) == (
            len(UA_STEPS_V) * len(SCREENS_A_V))
        # the Ua filter is that of the Transfer plot: nothing of the
        # Curves plot goes under it
        assert renderer.on_transfer.by_anode == {}

    def test_the_slice_at_the_supply_keeps_its_mark(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(0, screens=(250.0,)), "Ug1", True,
              families=False, ub=200.0)
        marked = [lb.text for lb in asked_labels(renderer.transfer_plot)
                  if t("plot.Ua_near_ub") in lb.text]
        assert marked == [
            f"{format_label('ua_value', 200.0)} {t('plot.Ua_near_ub')}"]

    def test_tubes_coloured_alike_have_a_label_each(
            self, renderer: PlotRenderer) -> None:
        strong = 1.2
        _draw(renderer, _pentode(TUBE_A) + _pentode(TUBE_B, gain=strong),
              "Ug1", True, families=False)
        labels = asked_labels(renderer.transfer_plot)
        assert len(labels) == 2 * len(UA_STEPS_V) * len(SCREENS_A_V)
        top = max(UG1_LEVELS_V)
        assert sorted(lb.end[1] for lb in labels) == pytest.approx(
            sorted(gain * (20.0 + top * 2.0 + screen / 25.0 + ua / 100.0)
                   for gain in (1.0, strong) for screen in SCREENS_A_V for ua in UA_STEPS_V))

    def test_in_the_family_mode_each_tube_has_its_labels(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(TUBE_A) + _pentode(TUBE_B, gain=0.9),
              "Ug1", True, families=True)
        labels = asked_labels(renderer.transfer_plot)
        assert len(labels) == 2 * len(UA_STEPS_V) * len(SCREENS_A_V)
        assert {lb.color for lb in labels} == {
            label_ink(shade) for color in (COLOR_A, COLOR_B)
            for shade in level_shades(color, len(SCREENS_A_V))}
        # no label names a level here: both numbers would be voltages
        assert not any(SEP in lb.text for lb in labels)
        assert not any(lb.names_level for lb in labels)

    def test_the_edges_of_a_fan_choose_their_places_first(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(0, screens=(250.0,)), "Ug1", True,
              families=False)
        first = {lb.text for lb in asked_labels(renderer.transfer_plot)
                 if lb.rank >= _FIRST_RANK}
        assert first == {format_label("ua_value", min(UA_STEPS_V)),
                         format_label("ua_value", max(UA_STEPS_V))}

    def test_the_curves_along_ua_have_no_edges(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(0, screens=(250.0,)), "Ua", False,
              families=False)
        assert all(lb.rank < _FIRST_RANK
                   for lb in asked_labels(renderer.curves_plot))

    def test_a_label_is_hidden_with_its_slice_and_its_level(
            self, renderer: PlotRenderer) -> None:
        plot = _draw(renderer, _pentode(0), "Ug1", True, families=False)
        for ua in UA_STEPS_V:
            renderer.set_transfer_ua_visibility([ua], renderer.ua_cluster_thr)
            assert [lb.text for lb in asked_labels(plot)] == [format_label("ua_value", ua)] * len(SCREENS_A_V)
            assert {lb.toPlainText() for lb in _labels(renderer, plot)} == {format_label("ua_value", ua)}
        renderer.set_transfer_ua_visibility(UA_STEPS_V, renderer.ua_cluster_thr)
        for screen in SCREENS_A_V:
            renderer.set_ug2_visibility([screen], renderer.ug2_cluster_thr)
            assert [lb.level for lb in asked_labels(plot)] == [screen] * len(UA_STEPS_V)

    def test_a_curve_of_the_curves_plot_is_hidden_with_its_level(
            self, renderer: PlotRenderer) -> None:
        plot = _draw(renderer, _pentode(0), "Ua", False, families=False)
        renderer.set_ug2_visibility([SCREENS_A_V[0]],
                                    renderer.ug2_cluster_thr)
        shown = _labels(renderer, plot)
        assert len(shown) == len(UG1_LEVELS_V)
        low, high = min(SCREENS_A_V), max(SCREENS_A_V)
        assert {lb.color.name() for lb in shown} == {
            label_ink(_map(renderer, SCREENS_A_V[0], low, high))}

    def test_a_pale_colour_is_darkened(self, renderer: PlotRenderer) -> None:
        shown = renderer.on_transfer
        renderer.transfer_plot.setRange(xRange=(0.0, 3.0), yRange=(0.0, 3.0), padding=0)
        shown.label_curves([LabelAsk(0, "25", None, (1.0, 1.0), QColor("#fde725"), False)])
        shown.labels.lay_out()
        (label,) = texts_on(renderer.transfer_plot)
        assert label.color.name() == label_ink("#fde725") != "#fde725"

    def test_the_next_drawing_starts_with_no_labels(
            self, renderer: PlotRenderer) -> None:
        plot = _draw(renderer, _pentode(0), "Ug1", True, families=False)
        first = list(texts_on(renderer.transfer_plot))
        _draw(renderer, _pentode(0, screens=(250.0,)), "Ug1", True,
              families=False)
        assert first and all(label.scene() is None for label in first)
        assert len(asked_labels(renderer.transfer_plot)) == len(UA_STEPS_V)
        # ... and the layout holds the new ones alone
        assert not set(map(id, first)) & set(
            map(id, _labels(renderer, plot)))

    def test_a_renderer_that_never_drew_has_nothing_to_filter(
            self, renderer: PlotRenderer) -> None:
        # vacuity-ok: there is no curve to hide and no label to lay out
        renderer.set_ug2_visibility([250.0], 2.0)
        renderer.set_transfer_ua_visibility([100.0], 2.0)
        renderer.set_sid_visibility({0})


class TestTheComputedCurves:
    """Gm, Rp and mu are worked out of a grid by another code path."""

    def test_the_colour_mode(self, renderer: PlotRenderer) -> None:
        renderer.render_curves(_pentode(TUBE_A) + _pentode(TUBE_B, SCREENS_B_V, gain=0.9), y_param="Gm", x_param="Ua",
                               series=SeriesShown(labels=LABELS, colors=COLORS, families=False))
        plot = renderer.curves_plot
        assert _curve_colors(plot) == {
            _map(renderer, screen, 150.0, 300.0)
            for screen in set(SCREENS_A_V) | set(SCREENS_B_V)}
        assert [text for text, _item in _legend(plot)] == [
            LABELS[TUBE_A], LABELS[TUBE_B]]
        assert len(asked_labels(renderer.curves_plot)) == (
            len(UG1_LEVELS_V) - 1) * (len(SCREENS_A_V) + len(SCREENS_B_V))

    def test_the_family_mode(self, renderer: PlotRenderer) -> None:
        renderer.render_curves(_pentode(TUBE_A) + _pentode(TUBE_B, SCREENS_B_V, gain=0.9), y_param="Gm", x_param="Ua",
                               series=SeriesShown(labels=LABELS, colors=COLORS))
        plot = renderer.curves_plot
        assert _curve_colors(plot) == (
            set(level_shades(COLOR_A, len(SCREENS_A_V)))
            | set(level_shades(COLOR_B, len(SCREENS_B_V))))
        assert len(_legend(plot)) == 2
        assert {label.level for label in asked_labels(renderer.curves_plot)} == {*SCREENS_A_V, *SCREENS_B_V}

    def test_one_series_names_its_levels_in_the_family_mode_alone(
            self, renderer: PlotRenderer) -> None:
        for families, entries in ((True, len(SCREENS_A_V)), (False, 0)):
            renderer.render_curves(_pentode(0), y_param="Gm", x_param="Ua", series=SeriesShown(families=families))
            assert len(_legend(renderer.curves_plot)) == entries

    def test_tubes_without_a_screen(self, renderer: PlotRenderer) -> None:
        renderer.render_curves(_triode(TUBE_A) + _triode(TUBE_B, gain=0.9), y_param="Gm", x_param="Ua",
                               series=SeriesShown(labels=LABELS, following={TUBE_A, TUBE_B}, colors=COLORS,
                                                  families=False))
        assert _curve_colors(renderer.curves_plot) == {COLOR_A, COLOR_B}
        assert renderer.on_curves.by_screen == {}


class TestTheCurvesAlongTheScreen:

    def test_several_tubes_are_a_colour_each(
            self, renderer: PlotRenderer) -> None:
        renderer.render_curves(_pentode(TUBE_A) + _pentode(TUBE_B, gain=0.9), y_param="Ia", x_param="Ug2",
                               series=SeriesShown(labels=LABELS, colors=COLORS))
        assert _curve_colors(renderer.curves_plot) == {COLOR_A, COLOR_B}

    def test_one_series_keeps_a_colour_per_curve(
            self, renderer: PlotRenderer) -> None:
        renderer.render_curves(_pentode(0), y_param="Ia", x_param="Ug2")
        assert _curve_colors(renderer.curves_plot) == set(
            renderer.style.palette[:len(UG1_LEVELS_V)])


class TestTheFiltersLayTheLabelsOutAgain:

    @staticmethod
    def _watched(renderer: PlotRenderer, monkeypatch: pytest.MonkeyPatch,
                 *plots: pg.PlotWidget) -> List[pg.PlotWidget]:
        """Which of the plots have their labels laid out, as it is done."""
        asked: List[pg.PlotWidget] = []
        for plot in plots:
            labels = lines_of(renderer, plot).labels
            monkeypatch.setattr(labels, "lay_out",
                                lambda plot=plot, real=labels.lay_out: (asked.append(plot), real()))
        return asked

    def test_the_ua_and_ug2_filters_of_the_transfer_plot(
            self, renderer: PlotRenderer,
            monkeypatch: pytest.MonkeyPatch) -> None:
        _draw(renderer, _pentode(0), "Ug1", True, families=False)
        asked = self._watched(renderer, monkeypatch, renderer.transfer_plot)
        renderer.set_transfer_ua_visibility(
            [UA_STEPS_V[0]], renderer.ua_cluster_thr)
        assert asked == [renderer.transfer_plot]
        renderer.set_ug2_visibility([SCREENS_A_V[0]], renderer.ug2_cluster_thr)
        assert asked == [renderer.transfer_plot] * 2

    def test_the_ug2_filter_of_the_curves_plot(
            self, renderer: PlotRenderer,
            monkeypatch: pytest.MonkeyPatch) -> None:
        _draw(renderer, _pentode(0), "Ua", False, families=False)
        asked = self._watched(renderer, monkeypatch, renderer.curves_plot)
        renderer.set_ug2_visibility([SCREENS_A_V[0]],
                                    renderer.ug2_cluster_thr)
        assert asked == [renderer.curves_plot]


class TestTheLabelsAreLaidOut:

    def test_two_tubes_with_the_same_curves_have_one_label_for_both(
            self, renderer: PlotRenderer, qapp: QApplication) -> None:
        plot = renderer.transfer_plot
        plot.resize(1000, 600)
        plot.setXRange(-9.0, -1.0, padding=0)
        # the slices end half a milliampere apart: two lines of text
        plot.setYRange(20.0, 27.0, padding=0)
        plot.show()
        qapp.processEvents()
        _draw(renderer, _pentode(TUBE_A, screens=(250.0,))
              + _pentode(TUBE_B, screens=(250.0,)), "Ug1", True,
              families=True)
        shown = _labels(renderer, plot)
        assert len(shown) == len({lb.curve_end for lb in shown}) == len(UA_STEPS_V)
        # laid out, they stand beside the ends, in the colour of neither tube
        assert all(lb.pos().x() != lb.curve_end[0] for lb in shown)
        assert {lb.color.name() for lb in shown} == {pg.mkColor(pg.getConfigOption("foreground")).name()}
        plot.close()


# ── the plot manager and the switch of the mode ───────────────────────

class TestThePlotManagerHandsTheModeOver:

    def test_the_mode_asked_for(self) -> None:
        box = checked(False)
        manager = plot_manager({"ug2_mode_series": box})
        assert manager._ug2_families_asked() is False
        box.isChecked.return_value = True
        assert manager._ug2_families_asked() is True
        manager.w = {}
        assert manager._ug2_families_asked() is True

    @pytest.mark.parametrize("method", ["_render_transfer", "_render_curves"])
    def test_both_plots_are_given_the_mode_and_the_colours(
            self, window, method: str) -> None:
        manager = window.plot_mgr
        manager.points = _pentode(TUBE_A) + _pentode(TUBE_B)
        manager.series_labels = dict(LABELS)
        manager.series_colors = dict(COLORS)
        for families in (True, False):
            window.ug2_mode_series.setChecked(families)
            window.ug2_mode_color.setChecked(not families)
            drawn = Drawings(manager.renderer)
            getattr(manager, method)(manager.points)
            (series,) = drawn.series()
            assert (series.families, series.colors) == (families, COLORS)

    def test_a_switch_of_the_mode_redraws_the_three_plots_once(
            self, window) -> None:
        manager = window.plot_mgr
        manager.points = _pentode(TUBE_A) + _pentode(TUBE_B)
        manager.series_labels = dict(LABELS)
        window.ug2_mode_color.setChecked(True)
        drawn = Drawings(manager.renderer)
        for turn, families in enumerate((True, False), start=1):
            window.ug2_mode_series.setChecked(families)
            window.ug2_mode_color.setChecked(not families)
            assert drawn.counts() == [turn] * 3
            assert [series.families for series in drawn.series()] == [families] * 3
