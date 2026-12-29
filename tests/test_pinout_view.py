"""The pinout drawing and the socket panel as painted widgets.

The geometry is pinned in ``test_pinout_layout.py``; here: that the
widget asks the layout for the side the user chose, says why when there
is nothing to draw, paints every basing of the catalogue in both views
with the colour of each electrode, and that the panel stands its sockets
and terminals where the panel data puts them. Expected names come from
the locale files themselves, never from the code under test.
"""
from __future__ import annotations

import logging
from typing import Dict, List

import pytest
from PySide6.QtCore import QPointF
from PySide6.QtGui import QColor, QImage, QPainter

import app.pinout_view as pv
from app.pinout_view import (
    CAPTION_JOINER,
    ELECTRODE_COLORS,
    ELECTRODE_NAME_KEYS,
    LABEL_JOINER,
    SECTION_MARKS,
    SECTION_SUBSCRIPTS,
    PanelMapView,
    PinoutFrame,
    PinoutPainter,
    PinoutView,
    label_box,
    label_runs,
    legend_html,
)
from app.ui_theme import (
    COLOR_ELECTRODE_ANODE,
    COLOR_ELECTRODE_CATHODE,
    COLOR_ELECTRODE_GRID1,
    COLOR_PANEL_ON,
    COLOR_PINOUT_PAPER,
)
from i18n_setup import t
from lm19.pinout_layout import FORM_ANODE, FORM_CATHODE, Pt, layout_pinout
from lm19.tube_bases import BASE_JUMBO4, BASE_NOVAL, BASE_OCTAL
from lm19.tube_catalog import (
    ELECTRODE_ANODE as A,
    ELECTRODE_CATHODE as K,
    ELECTRODE_GRID1 as G1,
    ELECTRODE_GRID3 as G3,
    ELECTRODE_HEATER as H,
    ELECTRODE_INTERNAL as IC,
    ELECTRODES,
    SECTION_FIRST,
    SECTION_SECOND,
    SECTION_SEPARATOR,
    SECTION_TRIODE,
    Basing,
    LayoutHints,
    PinElectrode,
    Source,
    catalogue,
    panel,
    parse_electrode,
)

pytestmark = pytest.mark.usefixtures("qapp")


SIDE_PX = 320
DRAWING_MIN_PX = 280     # a single drawing is never smaller
COMPARE_SIDE_PX = 200    # a drawing of the comparison of four tubes may shrink to this
SHADE_SYMBOL = 110       # the symbol is painted this much darker than its colour
SHADE_DOT = 130          # and the dot of a join darker still


def _basing(key: str, base: str, pins: Dict[int, List[str]]) -> Basing:
    return Basing(key=key, base=base,
                  pins={n: tuple(parse_electrode(tok, key) for tok in toks)
                        for n, toks in pins.items()},
                  top_caps=(), source=Source("https://example.invalid/x.pdf", 1, "x"),
                  cross_check=None, layout=LayoutHints())


def _image(widget, width: int = SIDE_PX, height: int = SIDE_PX) -> QImage:
    widget.resize(width, height)
    image = QImage(width, height, QImage.Format.Format_ARGB32)
    image.fill(QColor(COLOR_PINOUT_PAPER))
    widget.render(image)
    return image


class TestState:
    def test_the_side_the_user_chose_reaches_the_layout(self, monkeypatch):
        calls = []

        def spy(basing, *, from_above=False):
            calls.append(from_above)
            return layout_pinout(basing, from_above=from_above)

        monkeypatch.setattr(pv, "layout_pinout", spy)
        view = PinoutView()
        view.set_basing(catalogue().basings["9CV"])
        view.set_from_above(True)
        assert calls == [False, True]
        assert view.layout_shown().from_above and view.is_from_above()
        view.set_from_above(False)
        assert calls[-1] is False and not view.layout_shown().from_above

    def test_without_a_basing_the_view_says_so(self):
        view = PinoutView()
        view.set_basing(None)
        assert view.layout_shown() is None
        assert view.message() == t("pinout.no_basing") and view.caption() == ""

    def test_a_pinout_the_rules_cannot_draw_is_named_and_logged(self, caplog):
        sec = SECTION_SEPARATOR
        three = _basing("THREE", BASE_NOVAL, {
            1: [A + sec + SECTION_FIRST], 2: [G1 + sec + SECTION_FIRST],
            3: [K + sec + SECTION_FIRST], 4: [H], 5: [H],
            6: [A + sec + SECTION_SECOND], 7: [G1 + sec + SECTION_SECOND],
            8: [K + sec + SECTION_SECOND], 9: [A + sec + SECTION_TRIODE]})
        view = PinoutView()
        with caplog.at_level(logging.WARNING, logger=pv.__name__):
            view.set_basing(three)
        assert view.layout_shown() is None
        assert view.message() == t("pinout.cannot_draw")
        assert any("THREE" in r.getMessage() for r in caplog.records)

    def test_the_caption_names_the_side_and_an_octal_key(self):
        view = PinoutView()
        view.set_basing(catalogue().basings["9CV"])
        assert view.caption() == t("pinout.caption_bottom")
        view.set_from_above(True)
        assert view.caption() == t("pinout.caption_top")
        view.set_basing(catalogue().basings["8BD"])
        assert view.caption() == t("pinout.caption_top") + CAPTION_JOINER + t(
            "pinout.caption_key")

    def test_the_caption_names_the_bayonet_of_a_jumbo_base(self):
        view = PinoutView()
        view.set_basing(next(b for b in catalogue().basings.values()
                             if b.base == BASE_JUMBO4))
        assert view.caption() == t("pinout.caption_bottom") + CAPTION_JOINER + t(
            "pinout.caption_bayonet")

    def test_both_widgets_explain_themselves(self):
        assert PinoutView().toolTip() == t("tip.pinout_view")
        assert PanelMapView(panel()).toolTip() == t("tip.panel_map")
        assert not PinoutView().toolTip().startswith("tip.")


class TestPainting:
    @pytest.mark.parametrize("key", sorted(catalogue().basings))
    @pytest.mark.parametrize("above", [False, True])
    def test_every_catalogue_basing_paints_in_both_views(self, key, above):
        # the painter is driven directly, so an error in it fails the test
        # instead of being printed by Qt's paint event
        layout = layout_pinout(catalogue().basings[key], from_above=above)
        image = QImage(SIDE_PX, SIDE_PX, QImage.Format.Format_ARGB32)
        image.fill(QColor(COLOR_PINOUT_PAPER))
        painter = QPainter(image)
        PinoutPainter(painter, layout, PinoutFrame.fit(layout, SIDE_PX, SIDE_PX),
                      "caption").paint()
        painter.end()
        paper = QColor(COLOR_PINOUT_PAPER).rgb()
        inked = sum(1 for x in range(0, SIDE_PX, 4) for y in range(0, SIDE_PX, 4)
                    if image.pixel(x, y) != paper)
        assert inked > 0

    @pytest.mark.parametrize("key, form, token", [
        ("9CV", FORM_ANODE, COLOR_ELECTRODE_ANODE),
        ("8S", FORM_CATHODE, COLOR_ELECTRODE_CATHODE)])
    def test_each_electrode_is_painted_in_its_own_colour(self, key, form, token):
        # the expected colour is the theme's token, not the view's own table
        view = PinoutView()
        view.set_basing(catalogue().basings[key])
        image = _image(view)
        layout = view.layout_shown()
        shape = next(s for s in layout.shapes if s.form == form)
        middle = view.frame().at(Pt((shape.points[0].x + shape.points[-1].x) / 2,
                                    shape.points[0].y))
        got = QColor(image.pixel(round(middle.x()), round(middle.y())))
        want = QColor(token).darker(SHADE_SYMBOL)
        assert (got.red(), got.green(), got.blue()) == (want.red(), want.green(), want.blue())


    def test_the_dot_of_a_join_inside_the_tube_is_painted(self):
        # EL84: the suppressor is tied to the cathode lead; the dot is darker
        # than the lead it sits on
        view = PinoutView()
        view.set_basing(catalogue().basings["9CV"])
        image = _image(view)
        (join,) = view.layout_shown().joins
        point = view.frame().at(join.dot)
        got = QColor(image.pixel(round(point.x()), round(point.y())))
        want = QColor(COLOR_ELECTRODE_CATHODE).darker(SHADE_DOT)
        assert (got.red(), got.green(), got.blue()) == (want.red(), want.green(), want.blue())


def _pin_and_label(frame: PinoutFrame, spot) -> tuple:
    centre = frame.at(spot.at)
    return centre, spot.radius * frame.r, label_box(frame, spot)


def _distance_to_box(point: QPointF, box) -> float:
    nearest_x = min(max(point.x(), box.left()), box.right())
    nearest_y = min(max(point.y(), box.top()), box.bottom())
    return ((point.x() - nearest_x) ** 2 + (point.y() - nearest_y) ** 2) ** 0.5


class TestThePinLabels:
    """A label stands beside its pin, never over it, and inside the drawing —
    also a long one (three electrodes of a triode-pentode on one pin) and
    also in the narrow drawings of a comparison of four tubes."""

    @pytest.mark.parametrize("key", sorted(catalogue().basings))
    @pytest.mark.parametrize("size", [SIDE_PX, DRAWING_MIN_PX, COMPARE_SIDE_PX])
    def test_no_label_covers_its_pin(self, key, size):
        layout = layout_pinout(catalogue().basings[key])
        frame = PinoutFrame.fit(layout, size, size)
        for spot in layout.pins:
            centre, radius, box = _pin_and_label(frame, spot)
            assert _distance_to_box(centre, box) > radius, (key, spot.number)

    @pytest.mark.parametrize("key", sorted(catalogue().basings))
    @pytest.mark.parametrize("size", [SIDE_PX, DRAWING_MIN_PX, COMPARE_SIDE_PX])
    def test_no_label_covers_another_pin_or_label(self, key, size):
        # a top terminal is a pin too: a label over it hides the terminal
        for above in (False, True):
            layout = layout_pinout(catalogue().basings[key], from_above=above)
            frame = PinoutFrame.fit(layout, size, size)
            placed = [_pin_and_label(frame, spot) for spot in layout.pins]
            for i, (_, _, box) in enumerate(placed):
                for centre, radius, other in placed[:i] + placed[i + 1:]:
                    where = (key, above, layout.pins[i].number)
                    assert _distance_to_box(centre, box) > radius, where
                    assert not box.intersects(other), where

    @pytest.mark.parametrize("key", sorted(catalogue().basings))
    @pytest.mark.parametrize("size", [SIDE_PX, DRAWING_MIN_PX])
    def test_no_label_leaves_a_drawing_of_a_usual_size(self, key, size):
        layout = layout_pinout(catalogue().basings[key])
        frame = PinoutFrame.fit(layout, size, size)
        for spot in layout.pins:
            _, _, box = _pin_and_label(frame, spot)
            assert box.left() >= 0.0 and box.right() <= size, (key, spot.number)

    def test_a_label_leans_away_from_the_base_on_each_side(self):
        layout = layout_pinout(catalogue().basings["9CV"])
        frame = PinoutFrame.fit(layout, SIDE_PX, SIDE_PX)
        placed = [_pin_and_label(frame, spot) for spot in layout.pins]
        right = [(c, box) for c, _, box in placed if c.x() > frame.cx + frame.r / 2]
        left = [(c, box) for c, _, box in placed if c.x() < frame.cx - frame.r / 2]
        assert right and left
        assert all(box.left() > c.x() for c, box in right)     # starts past the pin
        assert all(box.right() < c.x() for c, box in left)     # ends before it

    def test_a_long_label_beside_a_pin_shrinks_the_base(self):
        # ECL82: pin 2 (right side) carries the pentode's cathode, g3 and the
        # shield; the base is drawn smaller than one with short labels
        short = PinoutFrame.fit(layout_pinout(catalogue().basings["9CV"]),
                                COMPARE_SIDE_PX, COMPARE_SIDE_PX)
        long = PinoutFrame.fit(layout_pinout(catalogue().basings["ECL82_basing"]),
                               COMPARE_SIDE_PX, COMPARE_SIDE_PX)
        assert long.r < short.r


class TestLabelsAndLegend:
    def test_a_pin_label_joins_its_electrodes_with_their_systems(self):
        assert label_runs([PinElectrode(K), PinElectrode(G3)]) == [
            (K, False), (LABEL_JOINER, False), (G3, False)]
        assert label_runs([PinElectrode(A, SECTION_SECOND)]) == [
            (A + SECTION_MARKS[SECTION_SECOND], False)]
        assert label_runs([PinElectrode(A, SECTION_TRIODE)]) == [
            (A, False), (SECTION_SUBSCRIPTS[SECTION_TRIODE], True)]
        assert label_runs([PinElectrode(IC)]) == [("i.c.", False)]

    def test_every_electrode_has_a_colour_and_a_name(self):
        assert set(ELECTRODE_COLORS) == ELECTRODES
        assert set(ELECTRODE_NAME_KEYS) == ELECTRODES

    def test_the_legend_names_and_colours_each_code_it_gets(self):
        html = legend_html([A, G1])
        for code, token in ((A, COLOR_ELECTRODE_ANODE), (G1, COLOR_ELECTRODE_GRID1)):
            assert t(ELECTRODE_NAME_KEYS[code]) in html
            assert token in html
        assert t(ELECTRODE_NAME_KEYS[K]) not in html


class TestPanelMap:
    def test_sockets_stand_where_the_panel_data_puts_them(self):
        view = PanelMapView(panel())
        view.resize(520, 220)
        centres = view.socket_centres()
        sockets = panel().sockets
        assert set(centres) == set(sockets)
        by_column = sorted(sockets, key=lambda s: sockets[s].column)
        xs = [centres[s][0].x() for s in by_column]
        assert xs == sorted(xs)
        for a in sockets:
            for b in sockets:
                if sockets[a].column == sockets[b].column:
                    assert centres[a][0].x() == pytest.approx(centres[b][0].x())
                if sockets[a].row < sockets[b].row:
                    assert centres[a][0].y() < centres[b][0].y()
        octal = next(s for s in sockets if sockets[s].base == BASE_OCTAL)
        noval = next(s for s in sockets if sockets[s].base == BASE_NOVAL)
        assert centres[octal][1] > centres[noval][1]

    def test_the_terminals_follow_the_panel_order(self):
        view = PanelMapView(panel())
        view.resize(520, 220)
        terminals = view.terminal_centres()
        assert [name for name, _ in terminals] == list(panel().external_signals)
        xs = [point.x() for _, point in terminals]
        assert xs == sorted(xs)

    def test_the_highlighted_socket_is_painted_lit(self):
        view = PanelMapView(panel())
        view.resize(520, 220)
        letter = sorted(panel().sockets)[1]
        centre, radius = view.socket_centres()[letter]
        point = QPointF(centre.x() - radius / 2, centre.y() - radius / 2)

        def colour_at() -> QColor:
            image = _image(view, 520, 220)
            return QColor(image.pixel(int(point.x()), int(point.y())))

        assert colour_at().rgb() != QColor(COLOR_PANEL_ON).rgb()
        view.set_highlight(letter)
        assert view.highlight() == letter
        assert colour_at().rgb() == QColor(COLOR_PANEL_ON).rgb()
