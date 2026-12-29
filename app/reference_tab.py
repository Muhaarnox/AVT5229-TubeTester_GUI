"""The Reference tab: the tube reference, with actions that take the tube
selected to the other tabs.

The tab is built empty and reads its data when it is shown (and again on
every later showing, so the counts of the user's records follow new
measurements): building the main window touches no data folder.
"""
from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import Signal
from PySide6.QtGui import QShowEvent
from PySide6.QtWidgets import QPushButton, QVBoxLayout, QWidget

from app.tube_browser import ReferenceData, TubeBrowser, empty_reference_data, load_reference_data
from app.ui_theme import apply_tight
from i18n_setup import t


class ReferenceTab(QWidget):
    """The reference as a tab; the actions ask the main window to act."""

    measure_requested = Signal(str)      # use this tester entry on Measure
    health_requested = Signal(str)       # ... on Tube health
    compare_requested = Signal(str, list)   # show its scans in Compare, these files ticked

    def __init__(self, parent: Optional[QWidget] = None, *,
                 data_loader: Callable[[], ReferenceData] = load_reference_data) -> None:
        super().__init__(parent)
        self._loader = data_loader
        lay = apply_tight(QVBoxLayout(self))
        self.browser = TubeBrowser(empty_reference_data())
        lay.addWidget(self.browser)
        actions = self.browser.card.w.actions
        self.measure_button = QPushButton(t("tubes.action_measure"))
        self.measure_button.setToolTip(t("tip.tubes_action_measure"))
        self.health_button = QPushButton(t("tubes.action_health"))
        self.health_button.setToolTip(t("tip.tubes_action_health"))
        self.compare_button = QPushButton(t("tubes.action_compare"))
        self.compare_button.setToolTip(t("tip.tubes_action_compare"))
        for button in (self.measure_button, self.health_button, self.compare_button):
            actions.addWidget(button)
        self.measure_button.clicked.connect(lambda: self._ask(self.measure_requested))
        self.health_button.clicked.connect(lambda: self._ask(self.health_requested))
        self.compare_button.clicked.connect(lambda: self._ask(self.compare_requested, []))
        overlay = self.browser.card.w.overlay
        overlay.allow_opening()
        overlay.open_requested.connect(self.compare_requested)
        self.browser.row_selected.connect(lambda _key: self._follow())
        self._follow()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        self.reload()
        super().showEvent(event)

    def reload(self) -> None:
        """Read the rows again (the user's record counts may have grown)."""
        self.browser.set_data(self._loader())
        self._follow()

    def _ask(self, signal: Signal, *more: object) -> None:
        record = self.browser.card.record()
        if record is not None and not record.reference_only:
            signal.emit(record.key, *more)

    def _follow(self) -> None:
        record = self.browser.card.record()
        measurable = record is not None and not record.reference_only
        self.measure_button.setEnabled(measurable)
        self.health_button.setEnabled(measurable)
        self.compare_button.setEnabled(measurable and record.measurements > 0)
