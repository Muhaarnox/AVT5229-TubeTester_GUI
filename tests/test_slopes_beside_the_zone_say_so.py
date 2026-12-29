"""S, R and K read off the curves beside the zone have a mark wherever they stand.

With the centre of the zone on the edge of the scan the slopes are those of one
side of it: S of an EL84 came out at 8.9 of 10.1. The window marked them with "~";
the file, the report and the comparison gave them like any others.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pytest
from PySide6.QtWidgets import QApplication

from app.compare_report import build_comparison_fragments, compared_measurement
from app.compare_words import none_measured, srk_words
from app.main_window import MainWindow
from app.match_certificate import _measurements_table
from app.report import SrkBasis, build_report_lines
from app.tube_card_overlay import ScanOverlay
from i18n_setup import t, translator_for
from lm19.analysis import average_srk
from lm19.config import LampConfig, find_lamp, load_lamps
from lm19.constants import SRK_APPROXIMATE, SRK_METHOD_COMPUTED, TOPOLOGY_PENTODE
from lm19.csv_export import format_csv
from lm19.label_formats import NO_VALUE
from tests.test_tube_reference_overlay import _points as _scan_points, _record, _write

EN = translator_for("en")
BESIDE, WITHIN = ({"s": 8.94, "r": 38.0, "k": None, **mark} for mark in ({SRK_APPROXIMATE: True}, {}))
ZONE = {"ua_min": 240.0, "ua_max": 260.0, "ug1_min": -7.8, "ug1_max": -6.8}


@pytest.fixture
def lamp() -> LampConfig:
    return find_lamp(load_lamps(), "EL84")


def _points(lamp: LampConfig) -> List[Dict]:
    return [{"ua": lamp.ua, "ug1": lamp.ug1, "ug2": lamp.ug2, "ia": 0.9 * lamp.ia, "ig2": 4.9}]


@pytest.mark.parametrize("srk, mark", [(BESIDE, "~"), (WITHIN, "")])
class TestTheMark:

    def test_stands_in_the_report(self, srk: Dict, mark: str) -> None:
        lines = build_report_lines("EL84", "E1", srk=srk,
                                   srk_basis=SrkBasis(method=SRK_METHOD_COMPUTED, zone=ZONE))
        rows = {text.split("\t")[0][:2]: text.split("\t")[1] for role, text in lines if role == "row"}
        assert rows["S,"] == f"{mark}8.94" and rows["Ri"] == f"{mark}38.0"
        assert NO_VALUE in rows.values()                # (K is not known, and that is not approximate)
        notes = " ".join(text for role, text in lines if role == "note")
        assert EN("report.Srk_computed") in notes and (EN("report.Srk_approximate") in notes) is bool(mark)

    def test_stands_in_the_comparison(self, srk: Dict, mark: str, lamp: LampConfig) -> None:
        entry = {"lamp_type": "EL84", "lamp_id": "E1", "points": _points(lamp), "data": {"srk": srk}}
        words = srk_words(entry)
        assert words == {"s": f"{mark}8.94", "r": f"{mark}38.00", "k": NO_VALUE} and not none_measured(words)
        table = build_comparison_fragments([compared_measurement(entry, lamp, TOPOLOGY_PENTODE)], tr=EN)
        assert f">{mark}8.94<" in "".join(table) and f">{mark}38.0<" in "".join(table)

    def test_stands_beside_the_verdict(self, window: MainWindow, srk: Dict, mark: str) -> None:
        card = find_lamp(window.lamps, "EL84")
        window._update_quality_label(_points(card), card, srk, mode=TOPOLOGY_PENTODE)
        assert window.quality_label.text() == t(
            "msg.Quality_verdict", verdict=t("quality.Good"), ia="90", s=f"{mark}{8.94 / card.s * 100:.0f}")

    def test_stands_in_the_certificate(self, srk: Dict, mark: str, lamp: LampConfig) -> None:
        entry = {"lamp_type": "EL84", "lamp_id": "E1", "points": _points(lamp), "data": {"srk": srk}}
        table = _measurements_table([("E1", entry)], lambda _entry: lamp, lambda _entry: TOPOLOGY_PENTODE, EN)
        assert f">{mark}8.94<" in table

    def test_stands_in_the_reference(self, stores: Path, qapp: QApplication, srk: Dict, mark: str) -> None:
        """Among the scans of the user, against the card - S x Ri too."""
        path = _write(stores / "measurements" / "EL84", "E1__2026-08-06T10_00_00__scan.json",
                      points=_scan_points(), srk={**srk, "k": 340.0})
        overlay = ScanOverlay()
        overlay.set_record(_record())
        overlay.ensure_read()
        overlay.tick(path)
        cells = [overlay.table.item(1, column).text() for column in (1, 2, 3)]
        assert cells[0].startswith(f"{mark}8.94 ") and cells[1].startswith(f"{mark}38 ")
        assert cells[2] == t("tubes.ov_mu_is_s_ri", mu=f"{mark}340")

    def test_is_said_in_a_table(self, srk: Dict, mark: str, lamp: LampConfig) -> None:
        head, = [line for line in format_csv(_points(lamp), srk=srk).splitlines() if line.startswith("# S: ")]
        assert head.startswith("# S: 8.94 mA/V  R: 38.00 kOhm") and ("approximate" in head) is bool(mark)

    def test_goes_through_the_mean_of_several(self, srk: Dict, mark: str) -> None:
        assert average_srk([WITHIN, srk]).get(SRK_APPROXIMATE, False) is bool(mark)


def test_what_is_not_known_has_none() -> None:
    nothing = {"data": {"srk": {"s": None, "r": None, "k": None, SRK_APPROXIMATE: True}}}
    assert none_measured(srk_words(nothing))
