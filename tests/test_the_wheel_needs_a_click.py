"""The wheel turns a field the user has clicked into, and no other.

On its way down the page it passed over the heater voltage of the Measure tab
and switched the heater on, six notches to 110 % of it; over the list of tubes
it chose another one; over the panel of the amplifier it changed the limit of
the anode power where it was meant to scroll. Qt gives a field the focus by
the wheel itself, so a field "with the focus" was any under the pointer.
"""
from __future__ import annotations

from typing import Iterator, List
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import QPoint, QPointF
from PySide6.QtGui import Qt, QWheelEvent
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QScrollBar,
    QVBoxLayout,
    QWidget,
)

from app.main import WheelNeedsAClick, configure_application
from app.main_window import MainWindow
from app.widget_factory import NumberField, WholeNumberField


@pytest.fixture
def habit(qapp: QApplication) -> Iterator[None]:
    """The application as the program starts it."""
    kept = WheelNeedsAClick()
    qapp.installEventFilter(kept)
    yield
    qapp.removeEventFilter(kept)


def _notch(over: QWidget) -> bool:
    """A notch of the wheel over a widget; whether the widget took it. One it
    leaves goes to what it lies on."""
    event = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(), QPoint(0, 120),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                        Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(over, event)
    return event.isAccepted()


def _figure() -> NumberField:
    field = NumberField()
    field.setRange(0, 20)
    return field


def _whole() -> WholeNumberField:
    field = WholeNumberField()
    field.setRange(0, 20)
    return field


def _list() -> QComboBox:
    field = QComboBox()
    field.addItems(["EL84", "EL90", "ECC83"])
    field.setCurrentIndex(1)
    return field


def _says(field: QWidget) -> object:
    return field.currentIndex() if isinstance(field, QComboBox) else field.value()


@pytest.mark.usefixtures("habit")
class TestAField:

    @pytest.fixture(params=[_figure, _whole, _list], ids=["a figure", "a whole one", "a list"])
    def page(self, request: pytest.FixtureRequest, qapp: QApplication) -> Iterator[List[QWidget]]:
        """The field, and another one to have the focus."""
        window = QWidget()
        layout = QVBoxLayout(window)
        field, other = request.param(), _figure()
        for widget in (other, field):
            layout.addWidget(widget)
        window.show()
        window.activateWindow()
        other.setFocus()
        qapp.processEvents()
        yield [field, other]
        window.close()

    def test_is_not_turned_by_passing_over_it(self, page: List[QWidget]) -> None:
        field, _other = page
        stood = _says(field)
        assert not _notch(field)            # it scrolls the page
        assert _says(field) == stood and not field.hasFocus()
        assert field.focusPolicy() == Qt.FocusPolicy.StrongFocus

    def test_is_turned_once_clicked_into(self, page: List[QWidget]) -> None:
        field, _other = page
        stood = _says(field)
        field.setFocus()
        assert field.hasFocus()
        assert _notch(field)
        assert _says(field) != stood

    def test_a_scroll_bar_scrolls_without_a_click(self, qapp: QApplication) -> None:
        bar = QScrollBar(Qt.Orientation.Vertical)
        bar.setRange(0, 100)
        bar.setValue(50)
        bar.show()
        assert _notch(bar) and bar.value() != 50
        bar.close()


@pytest.mark.smoke_ui
@pytest.mark.usefixtures("habit")
def test_no_field_of_the_window_takes_the_focus_by_the_wheel(window: MainWindow) -> None:
    """Every figure and every list, on whatever tab."""
    fields = [field for kind in (QAbstractSpinBox, QComboBox) for field in window.findChildren(kind)]
    assert len(fields) > 100
    for field in fields:
        field.ensurePolished()
        assert field.focusPolicy() != Qt.FocusPolicy.WheelFocus, field.toolTip()


@pytest.mark.smoke_ui
@pytest.mark.usefixtures("habit")
def test_over_the_heater_voltage_nothing_is_sent(
        window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: List[float] = []
    monkeypatch.setattr(window, "_can_send_heater", lambda: sent.append(window.uh_input.value()))
    window.uh_input.ensurePolished()
    tube = window.lamp_combo.currentText()
    for field in (window.uh_input, window.ih_input, window.lamp_combo):
        _notch(field)
    assert sent == [] and window.lamp_combo.currentText() == tube


def test_the_application_gets_the_habit() -> None:
    application = MagicMock()
    configure_application(application)
    installed, = [call.args[0] for call in application.installEventFilter.call_args_list
                  if isinstance(call.args[0], WheelNeedsAClick)]
    # kept alive by the application it serves
    assert application.wheel_needs_a_click is installed
