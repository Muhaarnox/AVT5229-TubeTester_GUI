"""The probe of the tooltip ratchets (tests/_ui_probe.py) sees every kind
of control of ours and none of Qt's own parts.

A kind the probe drops is a kind every ratchet stops looking at, and
nothing fails: the probe is pinned here on a panel made for it.
"""
from __future__ import annotations

from typing import Iterator, List

import pytest
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialogButtonBox,
    QGroupBox,
    QLineEdit,
    QListWidget,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QTabWidget,
    QTableWidget,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from tests._ui_probe import interactive_children, tooltip_complaints

pytestmark = pytest.mark.usefixtures("qapp")


# Enough pages that the tab bar of a narrow panel shows its scroll arrows.
_PAGES = 12


@pytest.fixture
def panel() -> Iterator[QWidget]:
    widget = QWidget()
    widget.resize(120, 400)
    layout = QVBoxLayout(widget)
    for kind, name in ((QPushButton, "push"), (QToolButton, "tool"),
                       (QSlider, "slider"), (QTextEdit, "text"),
                       (QPlainTextEdit, "plain")):
        control = kind()
        control.setObjectName(name)
        layout.addWidget(control)
    ticked = QGroupBox("ticked")
    ticked.setObjectName("ticked")
    ticked.setCheckable(True)
    layout.addWidget(ticked)
    for name, cls in (("shown", QTextEdit), ("shown_plain", QPlainTextEdit)):
        shown = cls()
        shown.setObjectName(name)
        shown.setReadOnly(True)
        layout.addWidget(shown)
    plain_box = QGroupBox("plain box")
    plain_box.setObjectName("plain_box")
    layout.addWidget(plain_box)
    line = QLineEdit()
    line.setObjectName("line")
    line.setClearButtonEnabled(True)
    line.setText("something to clear")
    layout.addWidget(line)
    combo = QComboBox()
    combo.setObjectName("combo")
    combo.setEditable(True)
    layout.addWidget(combo)
    tabs = QTabWidget()
    tabs.setUsesScrollButtons(True)
    for page in range(_PAGES):
        tabs.addTab(QWidget(), f"a long title of page {page}")
    layout.addWidget(tabs)
    for view in (QTableWidget(), QListWidget()):
        layout.addWidget(view)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
    layout.addWidget(buttons)
    widget.show()
    QApplication.processEvents()
    yield widget
    widget.close()


def _named(widgets: List[QWidget]) -> List[str]:
    return sorted(widget.objectName() for widget in widgets)


def test_every_kind_of_control_of_ours_is_seen(panel: QWidget) -> None:
    assert _named(interactive_children(panel)) == sorted([
        "push", "tool", "slider", "text", "plain", "ticked", "line", "combo"])


def test_qt_puts_parts_of_its_own_into_the_panel(panel: QWidget) -> None:
    """What the probe leaves out is there to be left out."""
    tab_bar_buttons = [button for button in panel.findChildren(QToolButton)
                       if button.objectName() != "tool"]
    assert len(tab_bar_buttons) >= 2
    assert panel.findChild(QComboBox, "combo").lineEdit() is not None


def test_a_control_without_a_tooltip_is_a_complaint(panel: QWidget) -> None:
    assert len(tooltip_complaints(panel)) == 8
    for control in interactive_children(panel):
        control.setToolTip("what it does")
    assert tooltip_complaints(panel) == []
