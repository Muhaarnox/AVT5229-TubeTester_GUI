"""Shared HTML → PDF printer for HTML-bodied reports.

Single source for the amplifier report, the matched-tubes certificate
and the comparative report: text set in the font and the sizes of the
paper (a point is a point on the page), figures that stay with their
captions, a footer on every page. The paper itself is that of the
measurement report (``app.report.pdf_on_paper``).

The pages are laid out here rather than by ``QTextDocument.print_``: a
flowing document separates a caption from its figure at a page break
and has nowhere to put a footer but its very end — one footer saying
"p. 1" on the last of four pages.
"""

import datetime as dt
import logging
from html import escape
from typing import Callable, List, Optional, Tuple

from PySide6.QtCore import QRectF, QSizeF
from PySide6.QtGui import QPainter, QPdfWriter, QPixmap, QTextDocument

from app.report import DOCUMENT_WHEN, paper_font, pdf_on_paper
from app.ui_theme import COLOR_MUTED_TEXT
from lm19.version import APP_VERSION

log = logging.getLogger(__name__)

# ── module local constants ──
# A figure takes this share of the page width: two figures of a plot's
# usual proportions then stand on one page with their captions.
FIGURE_WIDTH_SHARE = 0.85
# White space under a figure, as a share of the page height.
FIGURE_GAP_SHARE = 0.012

# How a table of a report opens: one plain line between its cells, a
# little air in a cell. Left to the "border" attribute alone, every
# cell is framed on its own and the frames are embossed — two lines of
# two shades between any two cells.
TABLE_OPEN = ("<table border='1' cellspacing='0' cellpadding='3' "
              "style='border-collapse:collapse; border-style:solid; "
              f"border-color:{COLOR_MUTED_TEXT}'>")
# The same for a table that takes the width of the page.
TABLE_OPEN_WIDE = TABLE_OPEN.replace("<table ", "<table width='100%' ")

# The footer of a page, as HTML, by the number of the page (from 1).
Footer = Callable[[int], str]


def report_footer(tr: Callable[..., str],
                  when: Optional[str] = None) -> Footer:
    """The footer every report carries: the program and its version,
    the date of the document, the number of the page — in the language
    of the document (``tr``). ``when`` — the date to print, now unless
    given; it is taken once, so every page of a document says the same.
    """
    stamp = when or dt.datetime.now().strftime(DOCUMENT_WHEN)

    def footer(page: int) -> str:
        text = tr("report.Footer", date=stamp, page=page,
                  version=APP_VERSION)
        return f'<p style="color:{COLOR_MUTED_TEXT}">{escape(text)}</p>'

    return footer


class _Pages:
    """The pages of one PDF being painted: where the next thing goes,
    and the footer each page gets when it is left."""

    def __init__(self, writer: QPdfWriter, painter: QPainter,
                 footer: Optional[Footer]) -> None:
        self._writer = writer
        self._painter = painter
        self._footer = footer
        self.width = float(writer.width())
        footer_height = (self._html(footer(1)).size().height()
                         if footer else 0.0)
        # what is left of a page for its body
        self.height = float(writer.height()) - footer_height
        self.number = 1
        self.y = 0.0

    def _document(self) -> QTextDocument:
        """A text document measured in the units of the PDF page, in the
        font of the printed documents. Left to itself a document counts
        a point in the pixels of the SCREEN: on a page of a finer grain
        its text comes out smaller than its font says — ten points
        printed as six."""
        doc = QTextDocument()
        doc.documentLayout().setPaintDevice(self._writer)
        doc.setDefaultFont(paper_font())
        return doc

    def _html(self, html: str) -> QTextDocument:
        """A text document as wide as the page."""
        doc = self._document()
        doc.setTextWidth(self.width)
        doc.setHtml(html)
        return doc

    def _draw(self, doc: QTextDocument, y: float) -> None:
        self._painter.save()
        self._painter.translate(0.0, y)
        doc.drawContents(self._painter)
        self._painter.restore()

    def _leave(self) -> None:
        """Put the footer on the page being left."""
        if self._footer:
            self._draw(self._html(self._footer(self.number)), self.height)

    def new_page(self) -> None:
        self._leave()
        self._writer.newPage()
        self.number += 1
        self.y = 0.0

    def text(self, html: str) -> None:
        """Flowing text from the top of the current page, over as many
        pages as it takes."""
        doc = self._document()
        doc.setPageSize(QSizeF(self.width, self.height))
        doc.setHtml(html)
        if doc.isEmpty():
            # nothing to draw: the page stays untouched for what follows
            return
        for page in range(doc.pageCount()):
            if page:
                self.new_page()
            self._painter.save()
            self._painter.translate(0.0, -page * self.height)
            doc.drawContents(self._painter, QRectF(
                0.0, page * self.height, self.width, self.height))
            self._painter.restore()
        end = doc.documentLayout().blockBoundingRect(doc.lastBlock())
        self.y = end.bottom() - (doc.pageCount() - 1) * self.height

    def figure(self, caption: str, pixmap: QPixmap) -> None:
        """A figure under its caption, the two on one page."""
        label = self._html(
            f'<p style="color:{COLOR_MUTED_TEXT}">{escape(caption)}</p>')
        label_height = label.size().height()
        gap = FIGURE_GAP_SHARE * self.height
        width = FIGURE_WIDTH_SHARE * self.width
        height = width * pixmap.height() / max(pixmap.width(), 1)
        room = self.height - label_height - gap
        if height > room:
            # a figure taller than a page is made to fit one
            width *= room / height
            height = room
        if self.y + label_height + height + gap > self.height:
            self.new_page()
        self._draw(label, self.y)
        self._painter.drawPixmap(
            QRectF(0.0, self.y + label_height, width, height), pixmap,
            QRectF(pixmap.rect()))
        self.y += label_height + height + gap

    def close(self) -> None:
        self._leave()


def print_html_pdf(
    path: str,
    fragments: List[str],
    images: List[Tuple[str, QPixmap]],
    footer: Optional[Footer] = None,
) -> None:
    """Write *fragments*, then *images* as captioned figures, as a PDF;
    *footer* gives the footer of each page by its number.

    Raises:
        OSError: when the output file cannot be written (locked by a
            viewer, missing directory) - :func:`app.report.pdf_on_paper`.
    """
    with pdf_on_paper(path) as (writer, painter):
        pages = _Pages(writer, painter, footer)
        pages.text("".join(fragments))
        for caption, pixmap in images:
            pages.figure(caption, pixmap)
        pages.close()
