"""The headless session must be able to render text.

A Qt platform without a font engine of its own builds its font database
with FreeType, which scans no system directory unless it is given one
(``QT_QPA_FONTDIR``, set in ``conftest``). When the database ends up
empty nothing fails: strings are laid out with fallback metrics and
painted as empty boxes. The damage is silent and spreads --
an exported pixmap and a generated PDF carry no readable text, and the
layout pins measure widths about twice too wide, so the window minimum
they describe is not the one a user sees.

These pins check the PROPERTY, not the mechanism, so they stay valid if
the environment variable or the directory ever changes: a real font
database, proportional metrics, and ink on a pixmap whose width follows
the glyphs.
"""
from __future__ import annotations


import pytest


pytest.importorskip("PySide6")

from PySide6.QtGui import (
    QFont,
    QFontDatabase,
    QFontInfo,
    QFontMetrics,
    QPainter,
    QPixmap,
)

from app.ui_theme import app_font

# Narrow and wide strings of the same length: with real glyphs the
# advances differ by a lot, with box fallback both are
# length x pixel-size and therefore equal.
_NARROW = "iiiiii"
_WIDE = "WWWWWW"
_INK_CANVAS = (240, 60)
# Where the string is painted on that canvas: far enough from the
# left edge and low enough that descenders stay inside it.
_INK_ORIGIN = (10, 40)


def _ink_width(text: str, font: QFont) -> int:
    """Width of the painted ink, measured on the pixmap itself."""
    pixmap = QPixmap(*_INK_CANVAS)
    pixmap.fill()
    painter = QPainter(pixmap)
    painter.setFont(font)
    painter.drawText(*_INK_ORIGIN, text)
    painter.end()

    image = pixmap.toImage()
    background = image.pixel(0, 0)
    columns = [x for x in range(image.width())
               for y in range(image.height())
               if image.pixel(x, y) != background]
    return (max(columns) - min(columns) + 1) if columns else 0


class TestTheSessionHasFonts:
    def test_the_font_database_is_not_empty(self, qapp) -> None:
        families = QFontDatabase.families()
        assert families, (
            "no font families: every rendered string in this session is an "
            "empty box"
        )

    def test_a_requested_family_is_the_one_resolved(self, qapp) -> None:
        family = QFontDatabase.families()[0]
        assert QFontInfo(QFont(family)).family() == family

    def test_metrics_are_proportional(self, qapp) -> None:
        """Box fallback gives every character the same width."""
        metrics = QFontMetrics(app_font())
        assert metrics.horizontalAdvance(_NARROW) < \
            metrics.horizontalAdvance(_WIDE)


class TestPaintedTextFollowsTheGlyphs:
    def test_ink_width_separates_narrow_from_wide(self, qapp) -> None:
        """The painter, not only the database: what is drawn is glyphs.

        Checked on the ink rather than on the metrics, because a font
        database can be present while the paint path still falls back.
        """
        font = app_font()
        assert _ink_width(_NARROW, font) < _ink_width(_WIDE, font)
