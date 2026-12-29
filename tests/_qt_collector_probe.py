"""A process that collects a cycle of Qt wrappers the way that kills a
test process — or the way the suite collects (``tests/_closed_windows``).

    python -m tests._qt_collector_probe plain|suite

The cycle: a widget, its layout and a label in it, and the wrapper of
the layout item of the label (``itemAt``: an object made by C++ and
owned by the layout). The widget is moved to an older generation before
the item is wrapped, so the collector's list reaches the item before the
layout. Run alone ``plain`` dies of heap corruption inside the
collection; ``suite`` exits normally. Run in a process of its own: a
test cannot survive the first.
"""
from __future__ import annotations

import faulthandler
import gc
import os
import sys

# ── module local constants ──
_CYCLES = 50
PLAIN = "plain"
SUITE = "suite"
DONE = "collected"


def main(how: str) -> int:
    faulthandler.enable()
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget

    from tests import _closed_windows

    application = QApplication.instance() or QApplication([])
    gc.disable()
    widgets = []
    for _ in range(_CYCLES):
        widget = QWidget()
        QVBoxLayout(widget).addWidget(QLabel("x"))
        widgets.append(widget)
    # the widgets move to the middle generation; the item wrappers made
    # below stay in the youngest, which a full collection lists first
    gc.collect(0)
    for widget in widgets:
        widget.cycle = [widget, widget.layout().itemAt(0)]
    del widgets, widget
    if how == SUITE:
        _closed_windows.collect_garbage()
    else:
        gc.collect()
    application.processEvents()
    print(DONE, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
