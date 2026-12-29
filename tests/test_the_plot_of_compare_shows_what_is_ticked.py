"""The plot of Compare shows the measurements ticked in its table.

A lamp taken out of the table left its curves and its line in the legend on
the plot - and "Export -> PDF" of the lamp left printed them under its name.
So did "Reload": every tick gone, every curve there.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pytest
from PySide6.QtCore import QItemSelectionModel

from app import compare_exports
from app.compare_tab import CompareTab
from lm19.constants import TOPOLOGY_PENTODE
from lm19.io_utils import write_json
from tests._plots import curves_on
from tests._tubes_to_match import measurement, of_the_store, press, scan
from tests.test_a_matrix_has_the_levels_of_the_scan import choose_export, tick


def _record(lamp_id: str, share: float) -> Dict:
    points = [{"ua": float(ua), "ug1": ug1, "ug2": 250.0, "ia": share * (ua / 10 + 4 * (ug1 + 12)), "ig2": 5.0}
              for ug1 in (-10.0, -8.0, -6.0) for ua in range(50, 301, 50)]
    return {"tube_type": "EL84", "lamp_id": lamp_id, "name": f"run of {lamp_id}", "points": points,
            "timestamp": "2026-12-01T10:00:00", "scan": {"ug2_mode": TOPOLOGY_PENTODE, "an": 1}}


@pytest.fixture
def tab(stores: Path, told: List[tuple]) -> CompareTab:
    """Three lamps read from the store, all of them ticked."""
    folder = stores / "measurements" / "EL84"
    folder.mkdir(parents=True)
    for number, share in ((1, 1.0), (2, 0.8), (3, 0.6)):
        write_json(folder / f"L{number}.json", _record(f"L{number}", share))
    tab = CompareTab()
    tab.files.reload()
    tick(tab, 0, 1, 2)
    assert _lamps_on(tab) == {"L1", "L2", "L3"}
    return tab


def _lamps_on(tab: CompareTab) -> set:
    """The lamps the plot has a line in its legend for; there are curves for
    as many of them."""
    legend = tab.curves.plot.getPlotItem().legend
    named = " ".join(label.text for _sample, label in legend.items) if legend is not None else ""
    lamps = {lamp_id for lamp_id in ("L1", "L2", "L3") if lamp_id in named}
    assert sum(len(curve.x) == 6 for curve in curves_on(tab.curves.plot)) == 3 * len(lamps)
    return lamps


def _remove(tab: CompareTab, lamp_id: str) -> None:
    """The row of a lamp selected, and the button pressed."""
    row = next(row for row, entry in enumerate(tab.rows.entries) if entry["lamp_id"] == lamp_id)
    tab.table.clearSelection()
    tab.table.selectionModel().select(
        tab.table.model().index(row, 1),
        QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows)
    press(tab, "compare.Remove_selected")


class TestThePlot:

    def test_a_lamp_taken_out_takes_its_curves_along(self, tab: CompareTab) -> None:
        _remove(tab, "L2")
        assert _lamps_on(tab) == {"L1", "L3"} == {entry["lamp_id"] for entry in tab.rows.ticked()}
        _remove(tab, "L1")
        _remove(tab, "L3")
        assert _lamps_on(tab) == set() and tab.rows.entries == []

    def test_so_does_a_reading_of_the_store_anew(self, tab: CompareTab) -> None:
        press(tab, "compare.Reload_measurements")
        assert _lamps_on(tab) == {entry["lamp_id"] for entry in tab.rows.ticked()}

    def test_measurements_brought_in_are_drawn_once(self, tab: CompareTab, monkeypatch: pytest.MonkeyPatch) -> None:
        """An import made again drew them three times: twenty-five seconds of a
        deaf window for fifty of them."""
        drawn: List[int] = []
        real = tab.curves.draw
        monkeypatch.setattr(tab.curves, "draw", lambda shown: (drawn.append(len(shown)), real(shown))[1])

        def brought() -> List[Dict]:
            return of_the_store([measurement(f"N{day}", scan(), day=day) for day in (1, 2, 3)])

        before = len(tab.rows.ticked())
        for _again in range(3):
            drawn.clear()
            tab.add_imported_entries(brought())
            assert drawn == [before + 3]
            assert len(tab.curves.drawn) == before + 3

    def test_a_measurement_brought_in_leaves_the_plot_as_it_is(self, tab: CompareTab) -> None:
        """What is ticked is drawn already: a view the user has moved is not
        set anew for a row nobody has ticked."""
        tick(tab, 0)
        ticked = tab.rows.ticked()
        drawn: List[int] = []
        tab._draw = lambda *_a: drawn.append(1)
        record = _record("L9", 1.0)
        tab.add_entry({"lamp_type": "EL84", "lamp_id": "L9", "name": "", "timestamp": "",
                       "points": record["points"], "data": record})
        assert tab.rows.ticked() == ticked and drawn == []

    def test_the_report_of_the_lamp_left_has_its_curves_alone(
            self, tab: CompareTab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """The picture of the document is the plot as it stands."""
        given: Dict[str, Any] = {}

        def export(**kwargs: Any) -> None:
            given.update(kwargs, lamps=_lamps_on(tab))
        monkeypatch.setattr(compare_exports, "export_pdf", export)
        tick(tab, 0, 1)
        first, second = (tab.rows.entries[row]["lamp_id"] for row in (0, 1))
        _remove(tab, second)
        choose_export(tab, "msg.Export_PDF")
        assert given["lamp_id"] == first and given["lamps"] == {first}
