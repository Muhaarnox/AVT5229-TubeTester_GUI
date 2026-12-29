"""The SPICE export with the user and the writers stood in for.

``export_spice`` asks the user three things -- its dialog, the file to write,
the message at the end -- and leaves the work to two writers of ``.sub`` files
and two generators of schematics. :class:`SpiceExport` answers for the user,
puts a stub in the place of every file and keeps what each of them was given.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Tuple

import pytest
from PySide6.QtWidgets import QDialog

import app.exports.spice as spice
import lm19.ltspice_asc as ltspice_asc
import lm19.spice_export as spice_export
from lm19.amplifier.constants import CIRCUIT_SE
from lm19.constants import MODEL_TYPE_KOREN, TOPOLOGY_PENTODE, TOPOLOGY_TRIODE


class AModel:
    """Some model of a triode, told from another by itself alone. (Its file has
    no pin for a screen.)"""

    model_type, topology = MODEL_TYPE_KOREN, TOPOLOGY_TRIODE


class SpiceExport:
    """The answers of the user; what the export then wrote, drew and said.

    ``caps`` tells whose capacitances the file of a tube carries: of a tube
    not named there it carries none.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, folder: Path, *,
                 file: str = "m.sub", circuit: str = CIRCUIT_SE, source: int = 0,
                 tube_a: Optional[int] = None, tube_b: Optional[int] = None,
                 loaded: bool = False, test_schematic: bool = False,
                 amp_schematic: bool = False, caps: Optional[Mapping[str, str]] = None) -> None:
        self.fits: List[Tuple[str, List[Dict], Optional[str]]] = []     # file, points, mode
        self.as_is: List[Tuple[str, object]] = []                       # file, model
        self.with_the_screen: List[float] = []      # ... its anode pin per mA of the anode
        self.named: List[Tuple[str, str, str]] = []                     # file, subcircuit, tube
        self.dates: List[str] = []                  # of the lamp of each file
        self.sized_by: List[List[Dict]] = []        # the points of each test schematic
        self.stages: List[ltspice_asc.AmpSchematicParams] = []      # of each amplifier schematic
        self.offered: List[str] = []                # the file names
        self.asked: List[Dict[str, Any]] = []       # what each dialog was handed
        self.told: List[str] = []
        self.warned: List[str] = []

        answers = SimpleNamespace(
            exec=lambda: QDialog.DialogCode.Accepted, source_sid=lambda: source,
            model_type=MODEL_TYPE_KOREN, use_loaded_model=loaded,
            generate_test_schematic=test_schematic, generate_amp_schematic=amp_schematic,
            amp_circuit=circuit, r_load="8", f_low=20.0,
            pp_tube_a_sid=tube_a, pp_tube_b_sid=tube_b)

        def written(path: str, subcircuit: str, tube: str, date: str,
                    **errors: Any) -> spice_export.SpiceFitResult:
            self.named.append((Path(path).name, subcircuit, tube))
            self.dates.append(date)
            Path(path).write_text("* stub\n", encoding="utf-8")
            caps_of = (caps or {}).get(tube)
            return spice_export.SpiceFitResult(
                model_type=TOPOLOGY_PENTODE, algorithm=MODEL_TYPE_KOREN, params={}, path=path,
                caps_of=caps_of, caps_borrowed=caps_of not in (None, tube), **errors)

        def fit(path: str, tube_type: str, points: List[Dict], topology: Optional[str] = None,
                model_type: str = "", mfg_date: str = "", reference: str = "") -> object:
            self.fits.append((Path(path).name, points, topology))
            return written(path, tube_type, reference, mfg_date,
                           rms_error=0.1, max_error=0.2, n_points=len(points))

        def as_is(path: str, model: object, tube_type: str = "", mfg_date: str = "",
                  reference: str = "", load_per_anode: float = 1.0) -> object:
            self.as_is.append((Path(path).name, model))
            self.with_the_screen.append(load_per_anode)
            # a model brings no figures of a fit with it
            return written(path, tube_type, reference, mfg_date,
                           rms_error=None, max_error=None, n_points=0)

        def draw_test_schematic(path: str, name: str, points: List[Dict], topology: str) -> None:
            self.sized_by.append(points)

        def draw_amp_schematic(path: str, name: str, points: List[Dict], topology: str,
                               stage: ltspice_asc.AmpSchematicParams, second: Optional[Path] = None) -> str:
            self.stages.append(stage)
            return str(Path(path).with_suffix(".asc"))

        def save(parent: object, title: str, name: str, kinds: str) -> Tuple[str, str]:
            self.offered.append(name)
            return str(folder / file), ""

        def failed(parent: object, title: str, text: str) -> None:
            raise AssertionError(f"the export failed: {text}")

        monkeypatch.setattr(spice, "SpiceExportDialog",
                            lambda parent, **given: self.asked.append(given) or answers)
        monkeypatch.setattr(spice.QFileDialog, "getSaveFileName", staticmethod(save))
        monkeypatch.setattr(spice_export, "fit_and_export_spice", fit)
        monkeypatch.setattr(spice_export, "export_spice_from_model", as_is)
        monkeypatch.setattr(ltspice_asc, "generate_test_schematic", draw_test_schematic)
        monkeypatch.setattr(ltspice_asc, "generate_amp_schematic", draw_amp_schematic)
        monkeypatch.setattr(spice.QMessageBox, "information", staticmethod(
            lambda parent, title, text: self.told.append(text)))
        monkeypatch.setattr(spice.QMessageBox, "warning", staticmethod(
            lambda parent, title, text: self.warned.append(text)))
        monkeypatch.setattr(spice.QMessageBox, "critical", staticmethod(failed))
