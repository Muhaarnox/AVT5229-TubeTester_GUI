"""A box a test has not foreseen fails that test, and with its words
(tests/_dialog_guard.py): waited for, it took the whole worker with it."""
from __future__ import annotations

from typing import Iterator

import pytest
from PySide6 import QtWidgets
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QDialog, QMessageBox, QPushButton

from tests import _dialog_guard
from tests._dialog_guard import NobodyAnswers

pytestmark = pytest.mark.usefixtures("qapp")

WORDS = "The tube stays under voltage. Go on?"


@pytest.fixture
def boxes() -> Iterator[list]:
    """The checks below come to a box on purpose: the check after the test
    must not count it against them."""
    yield _dialog_guard.shown
    _dialog_guard.shown.clear()


class TestABoxNobodyAnswers:

    @pytest.mark.parametrize("of, name", [
        (of, name) for of, names in _dialog_guard.STATIC.items() for name in names],
        ids=lambda part: getattr(part, "__name__", part))
    def test_opened_by_a_call_of_its_class(self, boxes: list, of: type, name: str) -> None:
        with pytest.raises(NobodyAnswers, match="stays under voltage"):
            getattr(of, name)(None, "Attention", WORDS)
        assert boxes == [f"{of.__name__}.{name}: Attention | {WORDS}"]

    def test_built_and_run(self, boxes: list) -> None:
        box = QMessageBox()
        box.setText(WORDS)
        with pytest.raises(NobodyAnswers, match="stays under voltage"):
            box.exec()

    def test_one_of_a_class_of_its_own(self, boxes: list) -> None:
        class Ours(QDialog):
            pass

        dialog = Ours()
        dialog.setWindowTitle("Export")
        with pytest.raises(NobodyAnswers, match="Ours: Export"):
            dialog.exec()

    def test_fails_a_test_that_did_not_hear_of_it(self, boxes: list) -> None:
        """The loop of Qt swallows what a slot raises."""
        try:
            QMessageBox.question(None, "Attention", WORDS)
        except NobodyAnswers:
            pass
        with pytest.raises(AssertionError, match="stays under voltage"):
            _dialog_guard.raise_if_shown()
        assert boxes == []

    def test_nothing_is_said_without_one(self) -> None:
        # vacuity-ok: silent without a box (its other side is pinned above)
        _dialog_guard.raise_if_shown()


class TestABoxSomebodyAnswers:

    def test_a_stand_in_is_not_touched(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_k: QMessageBox.Yes)
        assert QMessageBox.question(None, "Attention", WORDS) == QMessageBox.Yes
        assert _dialog_guard.shown == []

    def test_a_test_may_drive_a_real_one(self) -> None:
        box = QMessageBox()
        button: QPushButton = box.addButton("Go on", QMessageBox.ButtonRole.AcceptRole)
        QTimer.singleShot(0, button.click)
        with _dialog_guard.driven():
            box.exec()
        assert box.clickedButton() is button and _dialog_guard.shown == []
        with pytest.raises(NobodyAnswers):
            QtWidgets.QDialog().exec()
        _dialog_guard.shown.clear()
