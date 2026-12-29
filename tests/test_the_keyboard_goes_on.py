"""By the keyboard one gets out of a table, and Enter ends a figure.

The Tab key went round the cells of a table and never out of it; Enter in a
number of the model dialog fitted the model, added it and closed the window.
"""
from __future__ import annotations

from typing import Iterator, List
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractItemView, QAbstractSpinBox, QApplication, QDialog, QHeaderView, QLineEdit, QTableWidget, QVBoxLayout,
    QWidget,
)

from app.main import TabLeavesATable, configure_application
from app.main_window import MainWindow
from app.model_dialog import ModelDialog
from lm19.tube_sim import quick_pentode

pytestmark = pytest.mark.smoke_ui


@pytest.fixture
def habit(qapp: QApplication) -> Iterator[None]:
    """The application as the program starts it."""
    kept = TabLeavesATable()
    qapp.installEventFilter(kept)
    yield
    qapp.removeEventFilter(kept)


@pytest.mark.usefixtures("habit")
class TestATable:

    def test_the_tab_key_goes_on_to_the_next_field(self, qapp: QApplication) -> None:
        page = QWidget()
        layout, table, after = QVBoxLayout(page), QTableWidget(3, 3), QLineEdit()
        layout.addWidget(table)
        layout.addWidget(after)
        page.show()
        page.activateWindow()
        table.setCurrentCell(0, 0)
        table.setFocus()
        QTest.keyClick(table, Qt.Key.Key_Tab)
        assert page.focusWidget() is after
        page.close()

    def test_every_one_of_the_window(self, window: MainWindow) -> None:
        views = [view for view in window.findChildren(QAbstractItemView)
                 if not isinstance(view, QHeaderView)]
        assert any(view is window.calibration_tab.coeff_table for view in views)
        for view in views:
            view.ensurePolished()
        assert [view for view in views if view.tabKeyNavigation()] == []


def test_the_application_gets_the_habit() -> None:
    application = MagicMock()
    configure_application(application)
    installed, = [call.args[0] for call in application.installEventFilter.call_args_list
                  if isinstance(call.args[0], TabLeavesATable)]
    # kept alive by the application it serves
    assert application.tab_leaves_a_table is installed


class TestEnterInTheModelDialog:

    @pytest.fixture
    def dialog(self, qapp: QApplication) -> Iterator[ModelDialog]:
        made = ModelDialog(points=quick_pentode("EL84")[1])
        made.show()
        yield made
        made.close()

    @pytest.mark.parametrize("key", [Qt.Key.Key_Return, Qt.Key.Key_Enter])
    def test_ends_the_figure_and_no_more(
            self, dialog: ModelDialog, monkeypatch: pytest.MonkeyPatch, key: Qt.Key) -> None:
        added: List[int] = []
        monkeypatch.setattr(QDialog, "accept", lambda _self: added.append(1))
        fields = [field for field in dialog.findChildren(QAbstractSpinBox) if field.isVisibleTo(dialog)]
        assert dialog.ua_stop in fields
        for field in fields:
            field.setFocus()
            QTest.keyClick(field, key)
        assert added == [] and dialog.isVisible() and dialog.fit_info.text() == ""
