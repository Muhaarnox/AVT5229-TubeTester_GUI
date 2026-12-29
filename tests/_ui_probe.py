"""Shared probe for widget-tree ratchets.

What counts as an interactive control of ours — and what is Qt's own
plumbing — is a rule, not a detail, so it lives in one place. A second copy
would drift, and the copy that drifts is the one that stops catching a
widget added without a tooltip.
"""
from __future__ import annotations

from typing import List


def interactive_children(root) -> List:
    """Controls of ours inside *root*, Qt's internals left out.

    Excluded on purpose:

    * objects whose name starts with ``qt_`` — Qt's own children, such as
      the line edit inside every spin box;
    * the buttons Qt puts into a tab bar (its scroll arrows) and into a
      line edit (its clear button), named or not, and the line edit of an
      editable combo box, whose tooltip is the combo's;
    * anything under a ``QDialogButtonBox`` — the standard OK/Cancel of a
      dialog, whose text and behaviour the platform owns.

    The kinds are listed one by one rather than by their common base:
    ``QAbstractButton`` would also collect the nameless buttons Qt puts
    inside a tab bar or a scroll area, which belong to nobody here. A
    group box is a control when it can be ticked, a text box when it can
    be typed in. Tables and lists are views: their cells and headers carry
    the tooltips, one over the whole view would cover them.
    """
    from PySide6.QtWidgets import (
        QAbstractSlider,
        QAbstractSpinBox,
        QCheckBox,
        QComboBox,
        QDialogButtonBox,
        QGroupBox,
        QLineEdit,
        QPlainTextEdit,
        QPushButton,
        QRadioButton,
        QScrollBar,
        QTabBar,
        QTextEdit,
        QToolButton,
        QWidget,
    )

    kinds = (QPushButton, QComboBox, QAbstractSpinBox, QRadioButton,
             QCheckBox, QLineEdit, QToolButton, QAbstractSlider)
    found = []
    for widget in root.findChildren(QWidget):
        if isinstance(widget, QGroupBox):
            if not widget.isCheckable():
                continue
        elif isinstance(widget, (QTextEdit, QPlainTextEdit)):
            if widget.isReadOnly():
                continue
        elif not isinstance(widget, kinds) or isinstance(widget, QScrollBar):
            continue
        if widget.objectName().startswith("qt_"):
            continue
        if isinstance(widget, QToolButton) and isinstance(
                widget.parent(), (QTabBar, QLineEdit)):
            continue
        if isinstance(widget, QLineEdit) and isinstance(widget.parent(), QComboBox):
            continue
        parent = widget.parent()
        exempt = False
        while parent is not None:
            if isinstance(parent, QDialogButtonBox):
                exempt = True
                break
            parent = parent.parent()
        if not exempt:
            found.append(widget)
    return found


def widget_label(widget) -> str:
    """Something to name a widget by in a failure message."""
    name = widget.objectName()
    if not name and hasattr(widget, "text"):
        name = widget.text()
    return f"{type(widget).__name__}:{name or '?'}"


def tooltip_complaints(root, *, key_prefixes=("tip.",)) -> List[str]:
    """Every interactive control without a usable tooltip.

    A raw i18n key is a non-empty tooltip and garbage for the user, and so
    is one with an unfilled ``%{...}`` placeholder, so both count as
    missing.
    """
    complaints = []
    for widget in interactive_children(root):
        text = widget.toolTip().strip()
        if not text:
            complaints.append(f"{widget_label(widget)}: no tooltip")
        elif text.startswith(tuple(key_prefixes)) or "%{" in text:
            complaints.append(f"{widget_label(widget)}: raw key {text!r}")
    return complaints
