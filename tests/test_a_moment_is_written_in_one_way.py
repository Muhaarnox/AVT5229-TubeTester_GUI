"""A moment is written in one way all over the window, to the minute.

The history of the Health tab dropped the century, the table of Compare and that
of the calibration showed the record as it lies in the file, and the date of
manufacture was "08.1972" where it is typed and "72-08" where it is read.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QAbstractItemView, QDateEdit, QLabel

from app.main_window import MainWindow
from lm19.constants import VERDICT_GOOD
from lm19.health_measurements import save_health_measurement
from lm19.measurements import save_measurement
from tests._tubes_to_match import measurement, scan

pytestmark = pytest.mark.smoke_ui

STORED, SHOWN, MADE = "2026-11-17T12:56:33", "2026-11-17 12:56", "1972-08"
# As it lies in a file; to the second; without its century; day first.
OTHER_WAYS = re.compile(r"\d-\d\dT\d\d|\d\d:\d\d:\d\d|(?<![\d-])\d\d-\d\d(-\d\d)?(?![\d-])|\d\d\.\d{4}")


def _texts(window: MainWindow) -> Iterator[str]:
    """Whatever can be read in the window: labels, fields with a date, tables."""
    for label in window.findChildren(QLabel):
        yield label.text()
    for field in window.findChildren(QDateEdit):
        yield field.text()
    for view in window.findChildren(QAbstractItemView):
        model = view.model()
        for row in range(model.rowCount() if model is not None else 0):
            for column in range(model.columnCount()):
                yield str(model.index(row, column).data(Qt.ItemDataRole.DisplayRole) or "")


def test_by_every_part_of_the_window(window: MainWindow, stores: Path) -> None:
    taken = measurement("A1", scan())
    save_measurement("EL84", "A1", {**taken["data"], "timestamp": STORED, "lamp_id": "A1", "tube_type": "EL84",
                                    "name": "an evening", "mfg_date": MADE})
    save_health_measurement("EL84", "A1", {"timestamp": STORED, "tube_type": "EL84", "lamp_id": "A1", "name": "a test",
                                           "mfg_date": MADE, "health": {"index": 97.0, "verdict": VERDICT_GOOD}})
    window.compare_tab.files.reload()
    window.health_tab.tube_combo.setCurrentText("EL84")
    window.health_tab.lamp_id_edit.setText("A1")
    window.health_tab.history.reload()
    window.lamp_panel.set_mfg_date(MADE)
    window.calibration.set_channel("ua", "read", 1.01, 0.2, timestamp=STORED)
    window.calibration_tab._refresh_table()
    texts = list(_texts(window))
    assert [text for text in texts if OTHER_WAYS.search(text)] == []
    # (... in the history, in Compare, in the calibration)
    assert len([text for text in texts if SHOWN in text]) >= 3
    assert len([text for text in texts if text == MADE]) >= 3


@pytest.mark.parametrize("other", ["2026-11-17T12:56", "2026-11-17 12:56:33", "26-11-17 12:56", "72-08", "08.1972"])
def test_the_look_would_see_another_one(other: str) -> None:
    assert OTHER_WAYS.search(f"made {other}") and not OTHER_WAYS.search(f"made {SHOWN}, {MADE}, -8.5...-2.5 V, 250-300")
