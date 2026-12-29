"""The picker window that opens instead of a tube list, and the list that
opens it.

``TubeSelectorCombo`` is a ``QComboBox``: every caller that reads it,
fills it or sets it works as before. Only its list is replaced: a click,
or typing while it has focus, opens ``TubePickerDialog`` — the tube
reference with the typed text in its search — and the row chosen there
becomes the combo's current item, which sends the combo's usual signals.
A row can be chosen only if what it hands back is an item of the combo:
a tube for calculation only is shown, but cannot be chosen for a
measurement.
"""
from __future__ import annotations

from typing import Callable, Collection, Iterable, Optional, Tuple

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent, QScreen
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.tube_browser import ReferenceData, TubeBrowser, load_reference_data
from app.ui_theme import STYLE_MUTED_SMALL
from i18n_setup import t
from lm19.tube_reference import TubeRecord

# ── module local constants ──
_DIALOG_W_PX, _DIALOG_H_PX = 1320, 820
# of the screen's free area (without the taskbar) the window may take: its
# title bar and frame come on top, and the buttons at its foot must show
_SCREEN_SHARE = 0.9
_TYPING_MODIFIERS = Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier


def dialog_size(screen: Optional[QScreen]) -> Tuple[int, int]:
    """The size the window opens at: its own, but within the free area of
    the screen it opens on."""
    width, height = _DIALOG_W_PX, _DIALOG_H_PX
    if screen is not None:
        free = screen.availableGeometry()
        width = min(width, int(free.width() * _SCREEN_SHARE))
        height = min(height, int(free.height() * _SCREEN_SHARE))
    return width, height


def record_key(record: TubeRecord) -> Optional[str]:
    """What a row hands back by default: its own type."""
    return record.key


def record_model(record: TubeRecord) -> Optional[str]:
    """What a row hands back to a list of reference models: its model."""
    return record.model


class TubePickerDialog(QDialog):
    """The reference as a modal window with Choose and Cancel."""

    def __init__(self, data: ReferenceData, *, current: str = "", query: str = "",
                 choosable: Optional[Collection[str]] = None,
                 restriction: Optional[Iterable[str]] = None,
                 value_of: Callable[[TubeRecord], Optional[str]] = record_key,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(t("tubes.picker_title"))
        self.setModal(True)
        self._value_of = value_of
        self._choosable = frozenset(choosable) if choosable is not None else None
        self._chosen: Optional[str] = None
        outer = QVBoxLayout(self)
        self.browser = TubeBrowser(data)
        if restriction is not None:
            self.browser.set_row_restriction(restriction)
        outer.addWidget(self.browser, 1)
        row = QHBoxLayout()
        self.why_label = QLabel()
        self.why_label.setStyleSheet(STYLE_MUTED_SMALL)
        row.addWidget(self.why_label, 1)
        self.choose_button = QPushButton()
        self.choose_button.setDefault(True)
        self.choose_button.setToolTip(t("tip.tubes_choose"))
        self.cancel_button = QPushButton(t("tubes.cancel"))
        self.cancel_button.setToolTip(t("tip.tubes_cancel"))
        row.addWidget(self.choose_button)
        row.addWidget(self.cancel_button)
        outer.addLayout(row)
        self.choose_button.clicked.connect(self.choose)
        self.cancel_button.clicked.connect(self.reject)
        self.browser.row_selected.connect(lambda _key: self._follow())
        self.browser.row_activated.connect(lambda _key: self.choose())
        # only here does a double click choose: the tab of the reference has
        # nothing to choose for
        self.browser.status_label.setToolTip(
            t("tip.tubes_table") + " " + t("tip.tubes_table_choose"))
        if query:
            self.browser.set_search_text(query)
        if current:
            self.browser.select_key(current)
        self._follow()
        self.resize(*dialog_size(self.screen()))

    def value(self) -> Optional[str]:
        """What the selected row would hand back, or None when it cannot
        be chosen here."""
        key = self.browser.current_key()
        record = self.browser.record(key) if key else None
        if record is None:
            return None
        value = self._value_of(record)
        if value is None or (self._choosable is not None and value not in self._choosable):
            return None
        return value

    def chosen(self) -> Optional[str]:
        """The value chosen when the window was accepted."""
        return self._chosen

    def choose(self) -> None:
        value = self.value()
        if value is not None:
            self._chosen = value
            self.accept()

    def _follow(self) -> None:
        value = self.value()
        self.choose_button.setEnabled(value is not None)
        self.choose_button.setText(t("tubes.choose", tube=value) if value
                                   else t("tubes.choose_none"))
        key = self.browser.current_key()
        self.why_label.setText("" if value is not None or not key
                               else t("tubes.cannot_choose", tube=key))


class TubeSelectorCombo(QComboBox):
    """A tube list whose list is the picker window."""

    def __init__(self, parent: Optional[QWidget] = None, *,
                 data_loader: Callable[[], ReferenceData] = load_reference_data,
                 value_of: Callable[[TubeRecord], Optional[str]] = record_key,
                 only_choosable: bool = False) -> None:
        super().__init__(parent)
        self._loader = data_loader
        self._value_of = value_of
        self._only_choosable = only_choosable
        self._restriction: Optional[frozenset] = None

    def set_row_restriction(self, keys: Optional[Iterable[str]]) -> None:
        """Rows the picker shows (``None``: all of them)."""
        self._restriction = frozenset(keys) if keys is not None else None

    def set_data_loader(self, loader: Callable[[], ReferenceData]) -> None:
        """Where the picker reads its rows from each time it opens."""
        self._loader = loader

    def items(self) -> list:
        return [self.itemText(i) for i in range(self.count())]

    def showPopup(self) -> None:  # noqa: N802
        self.open_picker("")

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        text = event.text()
        if text.strip() and text.isprintable() and not event.modifiers() & _TYPING_MODIFIERS:
            self.open_picker(text)
            return
        super().keyPressEvent(event)

    def restriction_for(self, data: ReferenceData) -> Optional[frozenset]:
        """The rows the picker shows: those set by the host, and with
        ``only_choosable`` only the rows whose value is an item of the list."""
        keys = self._restriction
        if self._only_choosable:
            items = set(self.items())
            offered = frozenset(r.key for r in data.records if self._value_of(r) in items)
            keys = offered if keys is None else keys & offered
        return keys

    def current_row_key(self, data: ReferenceData) -> str:
        """The row the picker opens at: the one handing back the current
        item (the item itself when rows are tester entries)."""
        current = self.currentText()
        for record in data.records:
            if record.key == current and self._value_of(record) == current:
                return current
        return next((r.key for r in data.records if self._value_of(r) == current), current)

    def make_picker(self, query: str) -> TubePickerDialog:
        data = self._loader()
        return TubePickerDialog(data, current=self.current_row_key(data), query=query,
                                choosable=self.items(), restriction=self.restriction_for(data),
                                value_of=self._value_of, parent=self.window())

    def open_picker(self, query: str) -> Optional[str]:
        """Open the picker; the value chosen becomes the current item.
        Returns it, or None when the window was cancelled."""
        dialog = self.make_picker(query)
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return None
            value = dialog.chosen()
        finally:
            # the window is a child of the main window: kept, every opening
            # would leave a whole reference browser behind
            dialog.deleteLater()
        index = self.findText(value) if value is not None else -1
        if index >= 0:
            self.setCurrentIndex(index)
        return value
