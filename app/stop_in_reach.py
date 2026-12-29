"""The emergency stop in reach of whatever window is open.

A window opened over the main one takes its clicks: with the options of a
report on the screen the tube stood under its voltages, and the button that
takes them off, behind, heard nothing until they were closed. Over such a
window stands a button of its own while there is something to take off. And one
key does what the button does, whatever window it is pressed in.
"""
from __future__ import annotations

from typing import Callable, Optional

import shiboken6
from PySide6.QtCore import QCoreApplication, QEvent, QObject, Qt, QTimer
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QApplication, QDialog, QPushButton, QWidget

from app.ui_theme import STYLE_WARNING_BOLD
from i18n_setup import t

# ── module local constants ──
# The button comes and goes with the voltages while the window stays, and
# follows it over the screen.
_LOOK_MS = 300
_GAP_PX = 6
# Of no use to any field or list, and at the end of its row: found without looking.
_STOP_KEY = Qt.Key.Key_F12


def stop_tooltip() -> str:
    """What the button of the emergency stop says of itself, wherever it stands."""
    return t("tip.Reset_all", shortcut=QKeySequence(_STOP_KEY).toString())


class StopInReach(QObject):
    """*is_needed* - whether a run or a voltage is there to be taken off;
    *stop* - what takes it off."""

    def __init__(self, app: QApplication, is_needed: Callable[[], bool], stop: Callable[[], None]) -> None:
        super().__init__(app)
        self._is_needed, self._stop = is_needed, stop
        self._button: Optional[QPushButton] = None
        self._looks = QTimer(self)
        self._looks.setInterval(_LOOK_MS)
        self._looks.timeout.connect(self._look)
        app.installEventFilter(self)

    def eventFilter(self, _watched: QObject, event: QEvent) -> bool:
        kind = event.type()
        if kind == QEvent.Type.KeyPress and event.key() == _STOP_KEY:
            # (held down it comes again and again: one press is one stop)
            if not event.isAutoRepeat():
                self._stop()
            return True
        if kind in (QEvent.Type.MouseButtonPress, QEvent.Type.KeyPress):
            # A window of the system - of the files - shuts all of the
            # program, and nothing of it stands over one. What is opened next
            # is opened by this click or key.
            QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs, self._is_needed())
        elif kind == QEvent.Type.WindowBlocked and not self._looks.isActive():
            self._looks.start()
            QTimer.singleShot(0, self._look)
        return False

    def _look(self) -> None:
        over = QApplication.activeModalWidget()
        if over is None:
            self._looks.stop()
        if over is None or not self._is_needed():
            self._take_away()
        else:
            self._put_over(over)

    def _take_away(self) -> None:
        # (closed, a window takes the button it holds with it)
        if self._button is not None and shiboken6.isValid(self._button):
            self._button.hide()
            self._button.deleteLater()
        self._button = None

    def _put_over(self, window: QWidget) -> None:
        button = self._button
        if button is None or not shiboken6.isValid(button) or button.parentWidget() is not window:
            self._take_away()
            # a child of the window that shuts the others is not shut by it
            button = self._button = QPushButton(t("conn.Reset_all"), window)
            button.setWindowFlags(Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint)
            button.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
            # never the one that Enter presses
            button.setAutoDefault(False)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setStyleSheet(STYLE_WARNING_BOLD)
            button.setToolTip(stop_tooltip())
            button.clicked.connect(self._stop)
        # ... beside the window and whatever stands open over it: a message of
        # an error may be the larger of the two
        frame, size, room = window.frameGeometry(), button.sizeHint(), window.screen().availableGeometry()
        for over in window.findChildren(QDialog):
            if over.isWindow() and over.isVisible():
                frame = frame.united(over.frameGeometry())
        above = frame.top() - size.height() - _GAP_PX
        button.setGeometry(max(room.left(), min(frame.right(), room.right()) - size.width()),
                           above if above >= room.top() else min(frame.bottom() + _GAP_PX,
                                                                 room.bottom() - size.height()),
                           size.width(), size.height())
        if not button.isVisible():
            button.show()
