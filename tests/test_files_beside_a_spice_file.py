"""An export writes more files than the one the user names, and asks about each.

The dialog of the system asks about the file it names; ``<name>_B.sub`` of the
second tube and the schematics beside it were written over without a word.
"""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

import pytest
from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox

from app.exports import spice
from i18n_setup import t
from lm19.amplifier.constants import CIRCUIT_PP, CIRCUIT_SE
from lm19.constants import MODEL_TYPE_KOREN
from lm19.tube_sim import quick_pentode

pytestmark = pytest.mark.usefixtures("qapp")


class _Export:
    """An export of a pair of two tubes with both schematics into a folder."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, folder: Path, named: str = "EL84.sub",
                 circuit: str = CIRCUIT_PP) -> None:
        self.folder, self.asked, self.told = folder, [], []     # type: Path, List[tuple], List[str]
        self.answer: Any = None
        monkeypatch.setattr(spice, "SpiceExportDialog", lambda *_a, **_k: SimpleNamespace(
            exec=lambda: QDialog.DialogCode.Accepted, source_sid=lambda: 1, model_type=MODEL_TYPE_KOREN,
            use_loaded_model=False, generate_test_schematic=True, generate_amp_schematic=True,
            amp_circuit=circuit, r_load="8", f_low=20.0, pp_tube_a_sid=1, pp_tube_b_sid=2))
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a, **_k: (str(folder / named), ""))
        monkeypatch.setattr(QMessageBox, "information", staticmethod(
            lambda _parent, _title, text: self.told.append(text)))
        monkeypatch.setattr(QMessageBox, "question", staticmethod(
            lambda _parent, _title, text, _buttons, enter: self.asked.append((text, enter)) or (self.answer or enter)))
        self.points = [dict(point, series_id=sid) for sid in (1, 2) for point in quick_pentode("EL84")[1]]

    def __call__(self) -> None:
        spice.export_spice(
            parent=None, points=self.points, tube_type="EL84", all_points=self.points,
            series_labels={1: "one", 2: "two"},
            amp_params=spice.AmpSchematicParams(ub=300.0, ra_aa_ohm="8.0k", ug2=250.0))

    def beside(self) -> List[str]:
        """The files made beside the one that was named."""
        return sorted(path.name for path in self.folder.iterdir() if path.name != "EL84.sub")


@pytest.mark.parametrize("answer", [None, QMessageBox.StandardButton.Yes])
def test_those_that_are_there_are_asked_about(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, answer: Any) -> None:
    export = _Export(monkeypatch, tmp_path)
    export()
    assert export.asked == [] and len(export.told) == 1
    made = export.beside()
    assert len(made) == 5 and {"EL84_B.sub", "EL84.asy", "EL84_B.asy"} <= set(made)
    for path in tmp_path.iterdir():
        path.write_text("mine", encoding="utf-8")
    export.answer = answer
    export()
    (text, enter), = export.asked
    names = text.split(": ")[1].split(".\n")[0].split(", ")
    assert sorted(names) == made and enter == QMessageBox.StandardButton.No
    assert text == t("msg.Spice_beside_are_there", names=", ".join(names))
    kept = {path.name for path in tmp_path.iterdir() if path.read_text(encoding="utf-8") == "mine"}
    assert kept == ({"EL84.sub", *made} if answer is None else set())


def _names_asked_about(export: _Export) -> List[str]:
    (text, _enter), = export.asked
    return sorted(text.split(": ")[1].split(".\n")[0].split(", "))


@pytest.mark.parametrize("drawn_over", [(), ("EL84_B.asy",), ("EL84.asy", "EL84_B.asy")])
def test_a_symbol_is_asked_about_when_it_was_drawn_over(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, drawn_over: tuple) -> None:
    """A symbol is a copy of one the program has: the user is asked about it
    only where they have made it their own."""
    export = _Export(monkeypatch, tmp_path)
    export()
    for name in drawn_over:
        (tmp_path / name).write_text("mine", encoding="utf-8")
    export()
    assert _names_asked_about(export) == sorted(
        [name for name in export.beside() if not name.endswith(".asy")] + list(drawn_over))


def test_a_symbol_this_export_does_not_write_is_not_asked_about(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    export = _Export(monkeypatch, tmp_path, circuit=CIRCUIT_SE)
    export()
    assert not (tmp_path / "EL84_B.asy").exists()
    for name in ("EL84.asy", "EL84_B.asy"):
        (tmp_path / name).write_text("mine", encoding="utf-8")
    export()
    names = _names_asked_about(export)
    assert "EL84.asy" in names and "EL84_B.asy" not in names


@pytest.mark.parametrize("draws", [True, False], ids=["with schematics", "the model alone"])
def test_a_name_ltspice_does_not_find_is_asked_for_again(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, draws: bool) -> None:
    """A schematic naming a file in Cyrillic was written, and opened with "file
    not found". (A model without one may be called anything.)"""
    export = _Export(monkeypatch, tmp_path, circuit=CIRCUIT_SE)
    if not draws:
        choice = spice.SpiceExportDialog()
        choice.generate_test_schematic = choice.generate_amp_schematic = False
        monkeypatch.setattr(spice, "SpiceExportDialog", lambda *_a, **_k: choice)
    cyrillic = f"{chr(0x41B)}1.sub"
    answers = iter([cyrillic, "EL84_L1.sub"])
    offered, warned = [], []                        # type: List[str], List[str]
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda _parent, _title, name, _kinds: (
        offered.append(name), (str(tmp_path / next(answers)), ""))[1])
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda _parent, _title, text: warned.append(text)))
    export()
    assert {path.name for path in tmp_path.glob("*.sub")} == {"EL84_L1.sub" if draws else cyrillic}
    assert warned == [t("msg.Spice_name_for_ltspice", name=cyrillic)] * draws
    assert offered == ["EL84", str(tmp_path / cyrillic)][:1 + draws]


@pytest.mark.parametrize("kind", [".sub", ".lib"])
def test_the_schematic_names_the_files_that_are_there(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: str) -> None:
    """The second tube goes beside a library as a library, and the schematic
    asked for a ``.sub``: LTspice found no such file."""
    _Export(monkeypatch, tmp_path, "EL84" + kind)()
    stage, = [path for path in tmp_path.glob("*.asc") if "EL84_B" in path.read_text(encoding="utf-8")]
    included = re.findall(r"\.(?:include|lib)\s+\"?([^\"\s\\]+)", stage.read_text(encoding="utf-8"))
    assert {"EL84" + kind, "EL84_B" + kind} <= set(included)
    assert all((tmp_path / name).exists() for name in included)
    # ... and each tube of the pair is of its own file
    assert {"EL84", "EL84_B"} <= set(re.findall(r"SYMATTR Value (\S+)", stage.read_text(encoding="utf-8")))
