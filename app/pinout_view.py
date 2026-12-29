"""The pinout drawing and the tester's socket panel, painted.

``PinoutView`` paints what ``lm19.pinout_layout`` lays out for a basing:
the base outline with its pins, numbers and electrode labels, the
electrode symbol, the leads and the dots of joins inside the tube, and a
caption saying from which side the base is seen. ``PanelMapView`` paints
the tester's socket panel as the user sees it from the front, the socket
a tube goes into highlighted, and the strip of external terminals.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFontMetrics,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
)
from PySide6.QtWidgets import QWidget

from app.ui_theme import (
    COLOR_ELECTRODE_ANODE,
    COLOR_ELECTRODE_CATHODE,
    COLOR_ELECTRODE_FREE,
    COLOR_ELECTRODE_GRID1,
    COLOR_ELECTRODE_GRID2,
    COLOR_ELECTRODE_GRID3,
    COLOR_ELECTRODE_HEATER,
    COLOR_ELECTRODE_INTERNAL,
    COLOR_ELECTRODE_SHIELD,
    COLOR_PANEL_EDGE,
    COLOR_PANEL_FACE,
    COLOR_PANEL_LETTER,
    COLOR_PANEL_ON,
    COLOR_PANEL_ON_STRIP,
    COLOR_PANEL_SIGNAL_TEXT,
    COLOR_PANEL_SOCKET,
    COLOR_PINOUT_OUTLINE,
    COLOR_PINOUT_PAPER,
    COLOR_PINOUT_TEXT,
    COLOR_SECONDARY_TEXT,
    app_font,
    pinout_bold_font,
    pinout_small_font,
)
from i18n_setup import t
from lm19.label_formats import PARTS_SEPARATOR
from lm19.pinout_layout import (
    FORM_ANODE,
    FORM_CATHODE,
    FORM_FILAMENT,
    FORM_GRID,
    FORM_HEATER,
    FORM_PLATE,
    FORM_SHIELD,
    PinoutLayout,
    PinoutLayoutError,
    PinSpot,
    Pt,
    layout_pinout,
)
from lm19.tube_bases import (
    BASE_B7G,
    BASE_JUMBO4,
    BASE_NOVAL,
    BASE_OCTAL,
    BASE_RIMLOCK,
    BASE_UX4,
    MARK_BAYONET,
    MARK_RIM_PIP,
    MARK_SPIGOT_KEY,
)
from lm19.tube_catalog import (
    ELECTRODE_ANODE,
    ELECTRODE_BEAM_PLATES,
    ELECTRODE_CATHODE,
    ELECTRODE_FILAMENT,
    ELECTRODE_FILAMENT_TAP,
    ELECTRODE_FREE,
    ELECTRODE_GRID1,
    ELECTRODE_GRID2,
    ELECTRODE_GRID3,
    ELECTRODE_HEATER,
    ELECTRODE_HEATER_TAP,
    ELECTRODE_INTERNAL,
    ELECTRODE_SHIELD,
    SECTION_FIRST,
    SECTION_PENTODE,
    SECTION_SECOND,
    SECTION_TRIODE,
    Basing,
    Panel,
    PinElectrode,
    is_cap,
)

log = logging.getLogger(__name__)

# The colour of each electrode: pins, leads, symbol and legend agree.
ELECTRODE_COLORS: Dict[str, str] = {
    ELECTRODE_ANODE: COLOR_ELECTRODE_ANODE,
    ELECTRODE_GRID1: COLOR_ELECTRODE_GRID1,
    ELECTRODE_GRID2: COLOR_ELECTRODE_GRID2,
    ELECTRODE_GRID3: COLOR_ELECTRODE_GRID3,
    ELECTRODE_CATHODE: COLOR_ELECTRODE_CATHODE,
    ELECTRODE_BEAM_PLATES: COLOR_ELECTRODE_CATHODE,
    ELECTRODE_FILAMENT: COLOR_ELECTRODE_HEATER,
    ELECTRODE_FILAMENT_TAP: COLOR_ELECTRODE_HEATER,
    ELECTRODE_HEATER: COLOR_ELECTRODE_HEATER,
    ELECTRODE_HEATER_TAP: COLOR_ELECTRODE_HEATER,
    ELECTRODE_SHIELD: COLOR_ELECTRODE_SHIELD,
    ELECTRODE_INTERNAL: COLOR_ELECTRODE_INTERNAL,
    ELECTRODE_FREE: COLOR_ELECTRODE_FREE,
}
# What the legend calls each electrode.
ELECTRODE_NAME_KEYS: Dict[str, str] = {
    ELECTRODE_ANODE: "pinout.electrode_a",
    ELECTRODE_GRID1: "pinout.electrode_g1",
    ELECTRODE_GRID2: "pinout.electrode_g2",
    ELECTRODE_GRID3: "pinout.electrode_g3",
    ELECTRODE_CATHODE: "pinout.electrode_k",
    ELECTRODE_BEAM_PLATES: "pinout.electrode_bp",
    ELECTRODE_FILAMENT: "pinout.electrode_f",
    ELECTRODE_FILAMENT_TAP: "pinout.electrode_fct",
    ELECTRODE_HEATER: "pinout.electrode_h",
    ELECTRODE_HEATER_TAP: "pinout.electrode_hct",
    ELECTRODE_SHIELD: "pinout.electrode_s",
    ELECTRODE_INTERNAL: "pinout.electrode_ic",
    ELECTRODE_FREE: "pinout.electrode_nc",
}
# Datasheet notation beside a pin: the code itself, except for the two
# pins nothing is wired to.
_PIN_NOTATION = {ELECTRODE_INTERNAL: "i.c.", ELECTRODE_FREE: "n.c."}
# The system of a two-system tube: a prime or a small letter after the code.
SECTION_MARKS = {SECTION_FIRST: chr(0x2032), SECTION_SECOND: chr(0x2033)}
SECTION_SUBSCRIPTS = {SECTION_TRIODE: "T", SECTION_PENTODE: "P"}
LABEL_JOINER = " + "
CAPTION_JOINER = PARTS_SEPARATOR
_LEGEND_DOT = chr(0x25CF)

# ── module local constants ──
_MIN_SIZE_PX = 280
_PANEL_MIN_W_PX, _PANEL_MIN_H_PX = 280, 150
_PANEL_MAX_W_PX, _PANEL_MAX_H_PX = 560, 230
_WIDTH_SHARE = 0.84              # of the widget width the base may take
_RADIUS_SHARE = 0.36             # pin-circle radius per drawing size
_RADIUS_SHARE_CAP = 0.30         # smaller when a top cap needs room above
_CAP_SHIFT = 0.30                # and the base moves down by this many radii
_CAPTION_PAD_PX = 4
_LABEL_GAP_PX = 16               # from a pin's edge to the middle of a label above or below it
_LABEL_SIDE_GAP_PX = 6           # from a pin's edge to the near end of a label beside it
_LABEL_BOX_H_PX = 20
_LABEL_EDGE_PX = 4               # a label keeps this far from the edge of the widget
_SIDE_SINE = 0.2                 # a pin this far to a side bounds the base by its label
_RADIUS_FLOOR_SHARE = 0.2        # the base is not shrunk below this share of the size
_OUTLINE_PEN_PX = 2.2
_KEY_PEN_PX = 4.0
_KEY_INNER = 0.86                # the octal key runs from the outline to here
_PIP_SIZE = 0.07                 # the rimlock pip, in radii
_PIN_PEN_PX = 2.0
_LEAD_PEN_PX = 1.4
_HALO_PEN_PX = 5.0               # a lead crossing another interrupts it
_BAR_THICK = 0.05                # the anode bar, in radii
_THIN = 0.034                    # grids, cathode, heater
_CATHODE_LEG = 0.085
_DASH_GAP = 0.04
_HEATER_PEN = 1.25               # heater stroke, in thin widths
_DOT_RADIUS = 0.028
_SHADE_SYMBOL = 110              # QColor.darker() factors
_SHADE_LEAD = 115
_SHADE_RING = 120
_SHADE_LABEL = 130
_SUBSCRIPT_DROP = 0.25           # a small letter sits this far below the line
# the panel: a face with two rows of sockets, the terminal strip below
_PANEL_MARGIN_PX = 4
_PANEL_FACE_SHARE = 0.64
_PANEL_CORNER_PX = 8
_STRIP_CORNER_PX = 6
_ROW_TOP, _ROW_STEP = 0.30, 0.43   # socket rows, in face heights
_SOCKET_SIZE = {BASE_OCTAL: (0.40, 0.36), BASE_NOVAL: (0.25, 0.20),
                BASE_B7G: (0.19, 0.16), BASE_RIMLOCK: (0.25, 0.20),
                BASE_UX4: (0.40, 0.36), BASE_JUMBO4: (0.40, 0.36)}
_STRIP_GAP_PX = 8
_STRIP_LETTER_W_PX = 26
_STRIP_PAD_PX = 34
_TERMINAL_RADIUS_PX = 5.5
_TERMINAL_ROW = 0.36
_TERMINAL_LABEL_W_PX, _TERMINAL_LABEL_H_PX = 40, 16
_PANEL_PEN_PX, _PANEL_ON_PEN_PX = 1.2, 2.2


def label_runs(electrodes: Sequence[PinElectrode]) -> List[Tuple[str, bool]]:
    """The label of a pin as runs of text; ``True`` marks a small letter
    set low after the code (the system of a triode-pentode)."""
    runs: List[Tuple[str, bool]] = []
    for i, electrode in enumerate(electrodes):
        if i:
            runs.append((LABEL_JOINER, False))
        text = _PIN_NOTATION.get(electrode.code, electrode.code)
        runs.append((text + SECTION_MARKS.get(electrode.section or "", ""), False))
        if electrode.section in SECTION_SUBSCRIPTS:
            runs.append((SECTION_SUBSCRIPTS[electrode.section], True))
    return runs


def label_width(runs: Sequence[Tuple[str, bool]]) -> float:
    """How wide a pin label is drawn, in pixels."""
    normal, small = QFontMetrics(pinout_bold_font()), QFontMetrics(pinout_small_font())
    return float(sum((small if low else normal).horizontalAdvance(text) for text, low in runs))


def _label_gap(sine: float) -> float:
    """From a pin's edge to its label: to the middle of a label above or
    below the pin, to the near end of one beside it."""
    side = abs(sine)
    return _LABEL_GAP_PX * (1.0 - side) + _LABEL_SIDE_GAP_PX * side


def label_box(frame: "PinoutFrame", spot: PinSpot) -> QRectF:
    """Where the label of a pin is drawn: just outside the pin, centred
    above and below the base and leaning away from it towards the sides,
    so that a long label never covers its own pin."""
    width = label_width(label_runs(spot.electrodes))
    radius = spot.radius * frame.r
    if is_cap(spot.number):
        centre = frame.at(spot.at)
        middle_x, middle_y, sine = centre.x(), centre.y() - radius - _LABEL_GAP_PX, 0.0
    else:
        angle = math.radians(spot.angle)
        sine = math.sin(angle)
        reach = frame.r + radius + _label_gap(sine)
        middle_x, middle_y = frame.cx + reach * sine, frame.cy - reach * math.cos(angle)
    left = middle_x - width / 2.0 * (1.0 - sine)
    return QRectF(left, middle_y - _LABEL_BOX_H_PX / 2.0, width, _LABEL_BOX_H_PX)


def pin_label_text(electrodes: Sequence[PinElectrode]) -> str:
    """The label of a pin as plain text: the runs one after another."""
    return "".join(text for text, _ in label_runs(electrodes))


def legend_html(codes: Sequence[str]) -> str:
    """The legend under a drawing: a coloured dot and a name per electrode."""
    parts = [f'<span style="color:{ELECTRODE_COLORS[code]}">{_LEGEND_DOT}</span>&nbsp;'
             f'{_PIN_NOTATION.get(code, code)} &mdash; {t(ELECTRODE_NAME_KEYS[code])}'
             for code in codes]
    return "<br>".join(parts)


def _color(code: str) -> QColor:
    return QColor(ELECTRODE_COLORS.get(code, COLOR_ELECTRODE_INTERNAL))


class PinoutView(QWidget):
    """The pinout of one basing, seen from below or, mirrored, from above."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._basing: Optional[Basing] = None
        self._from_above = False
        self._layout: Optional[PinoutLayout] = None
        self._message = t("pinout.no_basing")
        self.setMinimumSize(_MIN_SIZE_PX, _MIN_SIZE_PX)
        self.setToolTip(t("tip.pinout_view"))

    # ── state ──
    def set_basing(self, basing: Optional[Basing]) -> None:
        self._basing = basing
        self._relayout()

    def set_from_above(self, from_above: bool) -> None:
        self._from_above = bool(from_above)
        self._relayout()

    def is_from_above(self) -> bool:
        return self._from_above

    def layout_shown(self) -> Optional[PinoutLayout]:
        return self._layout

    def message(self) -> str:
        """What the widget says instead of a drawing ("" when it draws)."""
        return self._message

    def caption(self) -> str:
        if self._layout is None:
            return ""
        text = t("pinout.caption_top") if self._from_above else t("pinout.caption_bottom")
        if self._layout.mark == MARK_SPIGOT_KEY:
            text += CAPTION_JOINER + t("pinout.caption_key")
        elif self._layout.mark == MARK_BAYONET:
            text += CAPTION_JOINER + t("pinout.caption_bayonet")
        return text

    def _relayout(self) -> None:
        self._layout = None
        if self._basing is None:
            self._message = t("pinout.no_basing")
        else:
            try:
                self._layout = layout_pinout(self._basing, from_above=self._from_above)
                self._message = ""
            except PinoutLayoutError as exc:
                log.warning("Pinout %s not drawn: %s", self._basing.key, exc)
                self._message = t("pinout.cannot_draw")
        self.update()

    def frame(self) -> Optional["PinoutFrame"]:
        """Where the layout shown lands in the widget at its present size."""
        if self._layout is None:
            return None
        return PinoutFrame.fit(self._layout, self.width(), self.height())

    # ── painting ──
    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        frame = self.frame()
        if self._layout is None or frame is None:
            painter.setPen(QColor(COLOR_SECONDARY_TEXT))
            painter.drawText(QRectF(self.rect()),
                             int(Qt.AlignmentFlag.AlignCenter) | int(Qt.TextFlag.TextWordWrap),
                             self._message)
            return
        PinoutPainter(painter, self._layout, frame, self.caption()).paint()


@dataclass(frozen=True)
class PinoutFrame:
    """Where a layout lands in a widget: the centre and radius of its pin
    circle in pixels, and the strip left for the caption below."""

    width: int
    height: int
    cx: float
    cy: float
    r: float
    caption_h: float

    @classmethod
    def fit(cls, layout: PinoutLayout, width: int, height: int) -> "PinoutFrame":
        caption_h = QFontMetrics(app_font()).height() + _CAPTION_PAD_PX
        size = min(width * _WIDTH_SHARE, height - caption_h)
        has_cap = any(is_cap(spot.number) for spot in layout.pins)
        r = size * (_RADIUS_SHARE_CAP if has_cap else _RADIUS_SHARE)
        # a long label beside a pin must not run past the edge of the
        # widget: the base shrinks until every label to a side fits
        half = width / 2.0 - _LABEL_EDGE_PX
        for spot in layout.pins:
            sine = abs(math.sin(math.radians(spot.angle)))
            if is_cap(spot.number) or sine < _SIDE_SINE:
                continue
            label = label_width(label_runs(spot.electrodes))
            room = half - _label_gap(sine) * sine - label / 2.0 * (1.0 + sine)
            r = min(r, room / ((1.0 + spot.radius) * sine))
        r = max(r, size * _RADIUS_FLOOR_SHARE)
        cy = (height - caption_h) / 2.0 + (r * _CAP_SHIFT if has_cap else 0.0)
        return cls(width, height, width / 2.0, cy, r, caption_h)

    def at(self, point: Pt) -> QPointF:
        return QPointF(self.cx + point.x * self.r, self.cy + point.y * self.r)


class PinoutPainter:
    """One paint of a layout into a frame."""

    def __init__(self, painter: QPainter, layout: PinoutLayout, frame: PinoutFrame,
                 caption: str) -> None:
        self.p = painter
        self.layout = layout
        self.frame = frame
        self.width, self.height = frame.width, frame.height
        self.caption_text = caption
        self.caption_h = frame.caption_h
        self.r, self.cx, self.cy = frame.r, frame.cx, frame.cy

    def at(self, point: Pt) -> QPointF:
        return self.frame.at(point)

    def paint(self) -> None:
        self._outline()
        for join in self.layout.joins:
            self._stroke(join.points, _color(join.electrode.code), halo=False)
        for lead in self.layout.leads:
            self._stroke(lead.points, _color(lead.electrode.code), halo=True)
        for shape in self.layout.shapes:
            self._shape(shape.form, shape.points, shape.dashes, _color(shape.electrode.code))
        self.p.setPen(Qt.PenStyle.NoPen)
        for join in self.layout.joins:
            if join.dot is not None:
                self.p.setBrush(QBrush(_color(join.to.code).darker(_SHADE_LABEL)))
                self.p.drawEllipse(self.at(join.dot), _DOT_RADIUS * self.r,
                                   _DOT_RADIUS * self.r)
        for spot in self.layout.pins:
            self._pin(spot)
        self.p.setFont(app_font())
        self.p.setPen(QColor(COLOR_SECONDARY_TEXT))
        self.p.drawText(QRectF(0, self.height - self.caption_h, self.width, self.caption_h),
                        Qt.AlignmentFlag.AlignCenter, self.caption_text)

    def _outline(self) -> None:
        dark = QColor(COLOR_PINOUT_OUTLINE)
        self.p.setPen(QPen(dark, _OUTLINE_PEN_PX))
        self.p.setBrush(QBrush(QColor(COLOR_PINOUT_PAPER)))
        self.p.drawEllipse(QPointF(self.cx, self.cy), self.r, self.r)
        angle = math.radians(self.layout.mark_angle)
        direction = Pt(math.sin(angle), -math.cos(angle))
        if self.layout.mark == MARK_SPIGOT_KEY:
            self.p.setPen(QPen(dark, _KEY_PEN_PX))
            self.p.drawLine(self.at(direction),
                            self.at(Pt(direction.x * _KEY_INNER, direction.y * _KEY_INNER)))
        elif self.layout.mark in (MARK_RIM_PIP, MARK_BAYONET):
            tip = 1.0 + _PIP_SIZE * 2
            side = Pt(-direction.y * _PIP_SIZE, direction.x * _PIP_SIZE)
            path = QPainterPath(self.at(Pt(direction.x * tip, direction.y * tip)))
            path.lineTo(self.at(Pt(direction.x + side.x, direction.y + side.y)))
            path.lineTo(self.at(Pt(direction.x - side.x, direction.y - side.y)))
            path.closeSubpath()
            self.p.fillPath(path, QBrush(dark))

    def _stroke(self, points: Sequence[Pt], color: QColor, halo: bool) -> None:
        path = QPainterPath(self.at(points[0]))
        for point in points[1:]:
            path.lineTo(self.at(point))
        if halo:
            under = QPen(QColor(COLOR_PINOUT_PAPER), _HALO_PEN_PX)
            under.setCapStyle(Qt.PenCapStyle.FlatCap)
            self.p.strokePath(path, under)
        pen = QPen(color.darker(_SHADE_LEAD), _LEAD_PEN_PX)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        self.p.strokePath(path, pen)

    def _shape(self, form: str, points: Sequence[Pt], dashes: int, color: QColor) -> None:
        r = self.r
        fill = QBrush(color.darker(_SHADE_SYMBOL))
        self.p.setPen(Qt.PenStyle.NoPen)
        self.p.setBrush(fill)
        if form in (FORM_HEATER, FORM_FILAMENT):
            pen = QPen(color.darker(_SHADE_SYMBOL), _THIN * _HEATER_PEN * r)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            pen.setCapStyle(Qt.PenCapStyle.FlatCap)
            self.p.setPen(pen)
            self.p.setBrush(Qt.BrushStyle.NoBrush)
            path = QPainterPath(self.at(points[0]))
            for point in points[1:]:
                path.lineTo(self.at(point))
            self.p.drawPath(path)
            return
        if form == FORM_SHIELD:
            pen = QPen(color.darker(_SHADE_SYMBOL), _LEAD_PEN_PX, Qt.PenStyle.DashLine)
            self.p.setPen(pen)
            self.p.drawLine(self.at(points[0]), self.at(points[-1]))
            return
        start, end = self.at(points[0]), self.at(points[-1])
        if form == FORM_PLATE:
            top, bottom = min(start.y(), end.y()), max(start.y(), end.y())
            part = (bottom - top) / 3.0
            for i in (0, 2):
                self.p.drawRect(QRectF(start.x() - _THIN * r / 2, top + i * part,
                                       _THIN * r, part))
            return
        left, right, y = start.x(), end.x(), start.y()
        if form == FORM_ANODE:
            self.p.drawRect(QRectF(left, y - _BAR_THICK * r / 2, right - left, _BAR_THICK * r))
        elif form == FORM_CATHODE:
            thin = _THIN * r
            self.p.drawRect(QRectF(left, y - thin / 2, right - left, thin))
            self.p.drawRect(QRectF(left, y - thin / 2, thin, _CATHODE_LEG * r))
            self.p.drawRect(QRectF(right - thin, y - thin / 2, thin, _CATHODE_LEG * r))
        elif form == FORM_GRID:
            thin, gap = _THIN * r, _DASH_GAP * r
            count = max(dashes, 1)
            dash = ((right - left) - (count - 1) * gap) / count
            for i in range(count):
                self.p.drawRect(QRectF(left + i * (dash + gap), y - thin / 2, dash, thin))

    def _pin(self, spot: PinSpot) -> None:
        code = spot.electrodes[0].code if spot.electrodes else ELECTRODE_FREE
        color = _color(code)
        centre = self.at(spot.at)
        radius = spot.radius * self.r
        self.p.setPen(QPen(color.darker(_SHADE_RING), _PIN_PEN_PX))
        self.p.setBrush(QBrush(QColor(COLOR_PINOUT_PAPER)))
        self.p.drawEllipse(centre, radius, radius)
        if not is_cap(spot.number):
            self.p.setFont(pinout_bold_font())
            self.p.setPen(QColor(COLOR_PINOUT_TEXT))
            self.p.drawText(QRectF(centre.x() - radius, centre.y() - radius,
                                   2 * radius, 2 * radius),
                            Qt.AlignmentFlag.AlignCenter, str(spot.number))
        self._label(label_box(self.frame, spot), label_runs(spot.electrodes),
                    color.darker(_SHADE_LABEL))

    def _label(self, box: QRectF, runs: List[Tuple[str, bool]], color: QColor) -> None:
        normal, small = pinout_bold_font(), pinout_small_font()
        x = box.left()
        self.p.setPen(color)
        for text, low in runs:
            self.p.setFont(small if low else normal)
            width = self.p.fontMetrics().horizontalAdvance(text)
            drop = self.p.fontMetrics().height() * _SUBSCRIPT_DROP if low else 0.0
            self.p.drawText(QRectF(x, box.top() + drop, width + 1, box.height()),
                            Qt.AlignmentFlag.AlignVCenter, text)
            x += width


class PanelMapView(QWidget):
    """The tester's socket panel from the front, one socket highlighted."""

    def __init__(self, panel: Panel, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._panel = panel
        self._highlight: Optional[str] = None
        self.setMinimumSize(_PANEL_MIN_W_PX, _PANEL_MIN_H_PX)
        self.setMaximumSize(_PANEL_MAX_W_PX, _PANEL_MAX_H_PX)
        self.setToolTip(t("tip.panel_map"))

    def set_panel(self, panel: Panel) -> None:
        self._panel = panel
        self.update()

    def set_highlight(self, letter: Optional[str]) -> None:
        self._highlight = letter
        self.update()

    def highlight(self) -> Optional[str]:
        return self._highlight

    def _face(self) -> QRectF:
        return QRectF(_PANEL_MARGIN_PX, _PANEL_MARGIN_PX,
                      self.width() - 2 * _PANEL_MARGIN_PX,
                      self.height() * _PANEL_FACE_SHARE)

    def socket_centres(self) -> Dict[str, Tuple[QPointF, float]]:
        """Each socket's centre and radius on the face, from the panel data."""
        face = self._face()
        columns = max((s.column for s in self._panel.sockets.values()), default=0.0) + 1.0
        cw = face.width() / columns
        out: Dict[str, Tuple[QPointF, float]] = {}
        for letter, socket in self._panel.sockets.items():
            x = face.left() + cw * (socket.column + 0.5)
            y = face.top() + face.height() * (_ROW_TOP + _ROW_STEP * socket.row)
            share, cap = _SOCKET_SIZE.get(socket.base, _SOCKET_SIZE[BASE_NOVAL])
            out[letter] = (QPointF(x, y), min(share * cw, cap * face.height()))
        return out

    def _strip(self) -> QRectF:
        face = self._face()
        top = face.bottom() + _STRIP_GAP_PX
        return QRectF(_PANEL_MARGIN_PX, top, self.width() - 2 * _PANEL_MARGIN_PX,
                      self.height() - top - _PANEL_MARGIN_PX)

    def terminal_centres(self) -> List[Tuple[str, QPointF]]:
        """The external terminals in the panel's order."""
        strip = self._strip()
        signals = self._panel.external_signals
        step = (strip.width() - _STRIP_PAD_PX - _PANEL_MARGIN_PX) / max(len(signals), 1)
        y = strip.top() + strip.height() * _TERMINAL_ROW
        return [(signal, QPointF(strip.left() + _STRIP_PAD_PX + step * (i + 0.5), y))
                for i, signal in enumerate(signals)]

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        on, off = QColor(COLOR_PANEL_ON), QColor(COLOR_PANEL_SOCKET)
        p.setPen(QPen(QColor(COLOR_PANEL_EDGE), _PANEL_PEN_PX))
        p.setBrush(QBrush(QColor(COLOR_PANEL_FACE)))
        p.drawRoundedRect(self._face(), _PANEL_CORNER_PX, _PANEL_CORNER_PX)
        p.setFont(pinout_bold_font())
        for letter, (centre, radius) in sorted(self.socket_centres().items()):
            lit = letter == self._highlight
            p.setPen(QPen(on if lit else off, _PANEL_ON_PEN_PX if lit else _PANEL_PEN_PX))
            p.setBrush(QBrush(on if lit else QColor(COLOR_PINOUT_PAPER)))
            p.drawEllipse(centre, radius, radius)
            p.setPen(QColor(COLOR_PINOUT_PAPER if lit else COLOR_PANEL_LETTER))
            p.drawText(QRectF(centre.x() - radius, centre.y() - radius, 2 * radius, 2 * radius),
                       Qt.AlignmentFlag.AlignCenter, letter)
        lit = self._highlight == self._panel.external_letter
        strip = self._strip()
        p.setPen(QPen(on if lit else QColor(COLOR_PANEL_EDGE),
                      _PANEL_ON_PEN_PX if lit else _PANEL_PEN_PX))
        p.setBrush(QBrush(QColor(COLOR_PANEL_ON_STRIP if lit else COLOR_PANEL_FACE)))
        p.drawRoundedRect(strip, _STRIP_CORNER_PX, _STRIP_CORNER_PX)
        p.setPen(on if lit else QColor(COLOR_PANEL_LETTER))
        p.drawText(QRectF(strip.left() + _PANEL_MARGIN_PX, strip.top(),
                          _STRIP_LETTER_W_PX, strip.height()),
                   Qt.AlignmentFlag.AlignVCenter, self._panel.external_letter)
        p.setFont(pinout_small_font())
        for signal, centre in self.terminal_centres():
            p.setPen(QPen(on if lit else off, _PANEL_PEN_PX))
            p.setBrush(QBrush(on if lit else QColor(COLOR_PINOUT_PAPER)))
            p.drawEllipse(centre, _TERMINAL_RADIUS_PX, _TERMINAL_RADIUS_PX)
            p.setPen(QColor(COLOR_PANEL_SIGNAL_TEXT))
            p.drawText(QRectF(centre.x() - _TERMINAL_LABEL_W_PX / 2,
                              centre.y() + _TERMINAL_RADIUS_PX,
                              _TERMINAL_LABEL_W_PX, _TERMINAL_LABEL_H_PX),
                       Qt.AlignmentFlag.AlignCenter, signal)
