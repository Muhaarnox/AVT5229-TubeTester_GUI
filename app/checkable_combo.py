"""QComboBox with checkable items for multi-select."""
from __future__ import annotations

from typing import Callable, Collection, Optional, Sequence

from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QPaintEvent, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (
    QComboBox, QStyle, QStyleOptionComboBox, QStylePainter, QWidget,
)

from i18n_setup import t
from lm19.label_formats import NO_VALUE


# ── module local constants ──
# What a style leaves empty at the ends of the text of a list, both together.
_TEXT_MARGIN_PX = 4


class CheckableComboBox(QComboBox):
    """Drop-down with checkboxes.  Emits *selectionChanged* when any
    item is toggled.  The collapsed text shows selected items or 'All'.

    A click or a key of the user is told of when the view is done with it: it
    goes on with the row it was made on, and an owner that makes the list anew
    in answer takes the row away from under it — the program was gone.
    """

    selectionChanged = Signal()

    _BY_HAND = (QEvent.Type.MouseButtonRelease, QEvent.Type.MouseButtonDblClick,
                QEvent.Type.KeyPress)

    def __init__(self, parent: Optional[QWidget] = None, *, placeholder: str = "Ug2") -> None:
        super().__init__(parent)
        self._placeholder = placeholder
        self._model = QStandardItemModel(self)
        self.setModel(self._model)
        self._model.dataChanged.connect(self._on_data_changed)
        self._updating = False
        # runs while an act of the user is being dealt with
        self._act = QTimer(self)
        self._act.setSingleShot(True)
        self._act.timeout.connect(self._act_is_over)
        self._toggled = self._watched = False
        # what the control is for; shown above the summary of the choice
        self._help = ""

    # ---- public API ----

    def unchecked_values(self) -> list[float]:
        """The values taken out of the choice."""
        checked = self.checked_values()
        return [value for value in self.all_values() if value not in checked]

    def set_items(self, values: list[float], *, unchecked: Sequence[float] = (),
                  tol: float = 0.0) -> None:
        """Replace all items with *values*, all checked but for those within
        *tol* of one of the *unchecked*. A whole voltage is written whole, as
        the list of one level beside it and the legends write it."""
        self._hold([(v, f"{v:g}", all(abs(v - out) > tol for out in unchecked)) for v in values])

    def _items(self) -> list[QStandardItem]:
        return [self._model.item(row) for row in range(self._model.rowCount())]

    def checked_values(self) -> list:
        """What the checked items stand for (UserRole)."""
        return [item.data(Qt.ItemDataRole.UserRole) for item in self._items()
                if item.checkState() == Qt.CheckState.Checked]

    def set_string_items(
        self,
        items: list[tuple[object, str]],
        *,
        checked_keys: Collection[object] | None = None,
    ) -> None:
        """Replace all items with (key, label) pairs.

        Args:
            items: list of (key, display_label) tuples.
            checked_keys: which keys to check. None = all checked.
        """
        self._hold([(key, label, checked_keys is None or key in checked_keys)
                    for key, label in items])

    def checked_keys(self) -> list:
        """The same of a list of (key, label) pairs."""
        return self.checked_values()

    def all_values(self) -> list:
        """Return all item values (UserRole), checked or not."""
        return [item.data(Qt.ItemDataRole.UserRole) for item in self._items()]

    def set_checked_values(self, values: list, *, tol: float = 0.0) -> None:
        """Programmatically check only *values* (numeric match ± tol).

        Does NOT emit ``selectionChanged`` — preset application must not
        be confused with a user edit (the caller applies visibility
        explicitly).
        """
        self._tick(lambda value: any(abs(value - float(target)) <= tol for target in values)
                   if isinstance(value, (int, float)) else value in values)

    def set_all_checked(self, checked: bool = True) -> None:
        self._tick(lambda _value: checked)

    def _tick(self, wanted: Callable[[object], bool]) -> None:
        """Check the items whose value is ``wanted``, and no others."""
        self._updating = True
        for item in self._items():
            item.setCheckState(Qt.CheckState.Checked if wanted(item.data(Qt.ItemDataRole.UserRole))
                               else Qt.CheckState.Unchecked)
        self._updating = False
        self._update_text()

    # ---- internals ----

    def _hold(self, rows: list[tuple[object, str, bool]]) -> None:
        """The list is of ``rows``: what each stands for, its text, its tick.
        One that is of them already is left alone, with the place of the user
        in it."""
        if rows != [(item.data(Qt.ItemDataRole.UserRole), item.text(),
                     item.checkState() == Qt.CheckState.Checked) for item in self._items()]:
            self._updating = True
            self._model.clear()
            for stands_for, text, checked in rows:
                item = QStandardItem(text)
                item.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
                item.setData(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked,
                             Qt.ItemDataRole.CheckStateRole)
                item.setData(stands_for, Qt.ItemDataRole.UserRole)
                self._model.appendRow(item)
            self._updating = False
        self._update_text()

    def showPopup(self) -> None:
        super().showPopup()
        if not self._watched:
            self._watched = True
            for part in (self.view(), self.view().viewport()):
                part.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() in self._BY_HAND:
            self._act.start()
        return super().eventFilter(watched, event)

    def _act_is_over(self) -> None:
        if self._toggled:
            self._toggled = False
            self.selectionChanged.emit()

    def _on_data_changed(self, *_args: object) -> None:
        self._update_text()
        if self._updating:
            return
        if self._act.isActive():
            self._toggled = True
        else:
            self.selectionChanged.emit()

    def _summary_text(self) -> str:
        items = self._items()
        if not items:
            return self._placeholder or t('plot.All')
        checked = [item.text() for item in items if item.checkState() == Qt.CheckState.Checked]
        if len(checked) == len(items):
            chosen = t('plot.All')
        else:
            chosen = ", ".join(checked) or NO_VALUE
        # (a list whose name stands beside it has none of its own)
        return f"{self._placeholder}: {chosen}" if self._placeholder else chosen

    def setToolTip(self, text: str) -> None:
        """Set what the control is for. The tooltip shows it, and under
        it what is checked now — the collapsed text may be cut short,
        and the summary alone used to replace the explanation."""
        self._help = text
        self._show_tooltip(self._summary_text())

    def _show_tooltip(self, summary: str) -> None:
        super().setToolTip(
            f"{self._help}\n\n{summary}" if self._help else summary)

    def _update_text(self) -> None:
        txt = self._summary_text()
        self.setCurrentText(txt)
        self._show_tooltip(txt)

    def paintEvent(self, event: QPaintEvent) -> None:
        """Override to show our summary text instead of current-item text."""
        painter = QStylePainter(self)
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        room = self.style().subControlRect(
            QStyle.ComplexControl.CC_ComboBox, opt, QStyle.SubControl.SC_ComboBoxEditField, self)
        # a list cut at the edge without a mark of it read as the whole of it
        opt.currentText = self.fontMetrics().elidedText(
            self._summary_text(), Qt.TextElideMode.ElideRight, room.width() - _TEXT_MARGIN_PX)
        painter.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, opt)
        painter.drawControl(QStyle.ControlElement.CE_ComboBoxLabel, opt)
