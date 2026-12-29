"""The button that takes the points of a protection out of the files.

It is the one button of the Compare tab that writes over a file of the user:
its tooltip said "Dead Data Detected", Enter answered its question with "Yes",
and "no dead data detected" was said of nothing looked at, and after a "No".
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox, QPushButton

from app.compare_tab import CompareTab
from i18n_setup import t
from lm19.constants import TOPOLOGY_PENTODE
from lm19.io_utils import write_json

pytestmark = pytest.mark.usefixtures("qapp")


def _record(dead: bool) -> Dict[str, Any]:
    """An EL84 at two screen voltages; the protection took the second."""
    def current(ua: float, ug1: float, ug2: float) -> float:
        return 0.02 if dead and ug2 == 250.0 else ug2 / 8.0 + ua / 30.0 + 3.0 * ug1

    return {"tube_type": "EL84", "lamp_id": "L1", "name": "run", "timestamp": "2026-12-01T10:00:00",
            "scan": {"ug2_mode": TOPOLOGY_PENTODE},
            "points": [{"ua": ua, "ug1": ug1, "ug2": ug2, "ia": current(ua, ug1, ug2), "ig2": 3.0}
                       for ug2 in (200.0, 250.0) for ug1 in (-6.0, -4.0) for ua in (150.0, 200.0, 250.0)]}


@pytest.fixture
def tab_of(tmp_path: Path) -> Callable[..., CompareTab]:
    """The tab with these records in its table, the first of them checked."""
    def made(*records: Dict[str, Any], checked: bool = True) -> CompareTab:
        tab = CompareTab()
        entries = []
        for number, record in enumerate(records):
            path = tmp_path / f"{number}.json"
            write_json(path, record)
            entries.append({"lamp_type": "EL84", "lamp_id": "L1", "name": record["name"],
                            "timestamp": record["timestamp"], "points": record["points"],
                            "data": record, "path": str(path)})
        tab.rows.entries = entries
        tab.rows.render()
        for row in range(tab.table.rowCount()):
            tab.table.item(row, 0).setCheckState(
                Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        return tab

    return made


def _button(tab: CompareTab) -> QPushButton:
    button, = [one for one in tab.findChildren(QPushButton) if one.text() == t("dead_data.Clean_btn")]
    return button


def _points_in(path: str) -> int:
    return len(json.loads(Path(path).read_text(encoding="utf-8"))["points"])


class TestTheButton:

    @pytest.fixture
    def boxes(self, monkeypatch: pytest.MonkeyPatch) -> Dict[str, List[tuple]]:
        """What it asks, with the answer Enter gives, and what it tells."""
        seen: Dict[str, List[tuple]] = {"asked": [], "told": []}

        def question(_parent: Any, title: str, text: str, buttons: Any, enter: Any = None) -> Any:
            seen["asked"].append((title, text, enter))
            return seen.get("answer", enter)

        monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
        monkeypatch.setattr(QMessageBox, "information", staticmethod(
            lambda _parent, title, text: seen["told"].append((title, text))))
        return seen

    def test_with_nothing_checked_says_that(
            self, tab_of: Callable[..., CompareTab], boxes: Dict[str, List[tuple]]) -> None:
        _button(tab_of(_record(dead=True), checked=False)).click()
        assert boxes == {"asked": [], "told": [
            (t("dead_data.Clean_btn"), t("dead_data.Nothing_checked"))]}

    def test_enter_leaves_the_file_as_it_is_and_nothing_is_said_of_it(
            self, tab_of: Callable[..., CompareTab], boxes: Dict[str, List[tuple]]) -> None:
        tab = tab_of(_record(dead=True))
        _button(tab).click()
        assert len(boxes["asked"]) == 1 and boxes["told"] == []
        assert _points_in(tab.rows.entries[0]["path"]) == 12

    def test_a_yes_takes_them_out(
            self, tab_of: Callable[..., CompareTab], boxes: Dict[str, List[tuple]]) -> None:
        boxes["answer"] = QMessageBox.StandardButton.Yes
        tab = tab_of(_record(dead=True))
        _button(tab).click()
        assert _points_in(tab.rows.entries[0]["path"]) == 6
        assert boxes["told"] == [(t("dead_data.Clean_btn"),
                                  t("dead_data.Clean_done", removed="6", remaining="6"))]

    def test_where_there_is_none_says_so(
            self, tab_of: Callable[..., CompareTab], boxes: Dict[str, List[tuple]]) -> None:
        _button(tab_of(_record(dead=False))).click()
        assert boxes == {"asked": [], "told": [
            (t("dead_data.Clean_btn"), t("dead_data.No_dead_data"))]}

    def test_its_tooltip_says_what_it_does(self, tab_of: Callable[..., CompareTab]) -> None:
        assert _button(tab_of()).toolTip() == t("tip.Compare_clean_dead")
