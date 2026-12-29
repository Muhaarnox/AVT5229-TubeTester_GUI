"""A group of settings that folds: unchecked, it hides what it holds."""
from __future__ import annotations

from typing import Optional

from PySide6.QtWidgets import QGroupBox, QWidget

# ── module local constants ──
# Dynamic property holding a child's pre-collapse visibility
_SAVED_VISIBLE = "_collapse_saved_visible"


class CollapsibleGroup(QGroupBox):
    """The checkbox in the title opens it and folds it up."""

    def __init__(self, title: str, *, collapsed: bool = False, parent: Optional[QWidget] = None) -> None:
        """The title is text, not a mnemonic: a single ``&`` in it is the
        mark of a shortcut key to Qt and is not drawn ("Source & Data" was
        shown as "Source  Data"). One that opens ``collapsed`` folds up what
        it holds when it is told that all of it is there (``is_filled``)."""
        super().__init__(title.replace("&", "&&"), parent)
        self._opens_collapsed = collapsed
        self.setCheckable(True)
        self.setChecked(not collapsed)
        self.toggled.connect(self._show_what_it_holds)

    def is_filled(self) -> None:
        """Everything has been put into the group."""
        if self._opens_collapsed:
            self._show_what_it_holds(False)

    def _show_what_it_holds(self, visible: bool) -> None:
        """Show/hide the group's children, PRESERVING state-driven hiding.

        A blanket ``setVisible(True)`` on expand resurrected widgets
        that circuit/method state logic had hidden (e.g. PP-only rows while
        an SE circuit is selected). Collapse records each child's explicit
        hidden flag; expand restores it. Residual: a state change made WHILE
        the group is collapsed still wins only after the next state update.
        """
        for child in self.findChildren(QWidget):
            if child.parent() != self:
                continue
            if visible:
                saved = child.property(_SAVED_VISIBLE)
                child.setVisible(True if saved is None else bool(saved))
            else:
                # isHidden() = explicit flag (isVisible() is False for any
                # child of a not-yet-shown window — offscreen tests included).
                child.setProperty(_SAVED_VISIBLE, not child.isHidden())
                child.setVisible(False)

    def show_inside(self, child: QWidget, visible: bool) -> None:
        """Show or hide a child by the state of the panel. In a collapsed
        group nothing is shown: the wish is kept where the expand reads it,
        so that a state changed while the group was collapsed is the state it
        opens in."""
        if self.isChecked():
            child.setVisible(visible)
        else:
            child.setProperty(_SAVED_VISIBLE, visible)
