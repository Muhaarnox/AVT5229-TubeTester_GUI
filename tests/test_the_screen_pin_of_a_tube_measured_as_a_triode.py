"""A model with a pin for the screen, of a tube that was measured with its screen
on the anode, holds only so.

Such a file was written without a word, and the schematics beside it fed the
screen from a supply of its own: at 300 V an EL84 measured at 45 mA drew 1.3.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional

import pytest

from app.exports.spice import export_spice
from i18n_setup import t
from lm19.amplifier.constants import CIRCUIT_PP, CIRCUIT_SE
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE_CONNECTED
from lm19.dempwolf import DempwolfModel, load_dempwolf_model
from lm19.label_formats import tracked_screen_text
from lm19.tube_sim import quick_triode
from tests._spice_rig import SpiceExport

pytestmark = pytest.mark.usefixtures("qapp")

SCAN, MODEL, OTHER_SCAN, OTHER_MODEL = range(4)
LABELS = {SCAN: "L1", MODEL: "L1, Dempwolf", OTHER_SCAN: "L2", OTHER_MODEL: "L2, Dempwolf"}


def _scan(sid: int, offset: Optional[float]) -> List[Dict]:
    """... with the screen that far from the anode; at 250 V of its own without."""
    return [{"ua": ua, "ug1": ug1, "ug2": 250.0 if offset is None else ua + offset, "ia": 30.0 + ug1 + ua / 50.0,
             "ig2": 3.0, "series_id": sid}
            for ua in (100.0, 200.0, 300.0) for ug1 in (-8.0, -6.0)]


def _pentode() -> DempwolfModel:
    """What a fit of Dempwolf's to either scan is: a model of a pentode."""
    return replace(load_dempwolf_model("12AX7"), topology=TOPOLOGY_PENTODE)


def _export(offset: Optional[float], model: object, other: Optional[float] = None) -> None:
    points = _scan(SCAN, offset) + _scan(OTHER_SCAN, other)
    mode = {SCAN: offset, OTHER_SCAN: other}
    export_spice(
        None, points, "EL84", all_points=points, series_labels=LABELS,
        series_models={MODEL: model, OTHER_MODEL: model}, series_model_parents={MODEL: SCAN, OTHER_MODEL: OTHER_SCAN},
        topology_of=lambda sid: TOPOLOGY_PENTODE if mode[sid] is None else TOPOLOGY_TRIODE_CONNECTED)


def _pin(offset: float) -> str:
    return t("msg.Spice_screen_on_the_anode", screen=tracked_screen_text(offset))


NO_SCHEMATIC = "msg.Spice_no_schematic_of_an_open_screen"


@pytest.mark.parametrize("offset", [0.0, -50.0, None])
def test_it_is_told_of_and_no_schematic_is_drawn(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, offset: Optional[float]) -> None:
    export = SpiceExport(monkeypatch, tmp_path, loaded=True, test_schematic=True, amp_schematic=True)
    if offset is not None:
        # (those there are not to be written over: nobody is asked about them)
        for name in ("m_test.asc", "m_amp.asc", "m.asy"):
            (tmp_path / name).write_text("mine", encoding="utf-8")
    _export(offset, _pentode())
    (told,), drawn = export.told, offset is None
    assert len(export.as_is) == 1 and (len(export.sized_by), len(export.stages)) == (drawn, drawn)
    assert (_pin(offset or 0.0) in told) is not drawn and (t(NO_SCHEMATIC) in told) is not drawn


def test_without_schematics_only_the_pin_is_spoken_of(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    export = SpiceExport(monkeypatch, tmp_path, loaded=True)
    _export(-50.0, _pentode())
    assert _pin(-50.0) in export.told[0] and t(NO_SCHEMATIC) not in export.told[0]


def test_a_model_of_three_pins_is_the_tube_as_it_was_measured(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    export = SpiceExport(monkeypatch, tmp_path, loaded=True, test_schematic=True, amp_schematic=True, circuit=CIRCUIT_SE)
    _export(0.0, quick_triode("12AU7")[0])
    assert _pin(0.0) not in export.told[0] and t(NO_SCHEMATIC) not in export.told[0]
    assert (len(export.sized_by), len(export.stages)) == (1, 1)


def test_so_it_is_with_both_tubes_of_a_pair(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    export = SpiceExport(monkeypatch, tmp_path, loaded=True, amp_schematic=True, circuit=CIRCUIT_PP,
                         tube_a=SCAN, tube_b=OTHER_SCAN)
    _export(0.0, _pentode(), other=0.0)
    assert len(export.as_is) == 2 and export.stages == []
    assert export.told[0].count(_pin(0.0)) == 2 and export.told[0].count(t(NO_SCHEMATIC)) == 1
