"""A SPICE file says whose interelectrode capacitances it carries.

A measurement gives none: the exporter completes the file from the
reference. The reference may have a set of the tube, a set of another tube
standing in for it, or none at all — the file, the result and the window
say which, and the tube is the one the data were taken on, not the one the
selector is set to for the next run.
"""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytest
from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox

import app.export_manager as export_manager
from app import plots_export
from app.compare_tab import CompareTab
from app.export_manager import spice_file_notes
from i18n_setup import t
from lm19.amp_engine import AmpParams
from lm19.amplifier.constants import CIRCUIT_PP
from lm19.constants import (
    MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_KOREN,
    MODEL_TYPE_REEFMAN,
    MODEL_TYPES,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.dempwolf import DempwolfModel, load_dempwolf_model
from lm19.label_formats import warned
from lm19.ltspice_asc import schematic_beside
from lm19.reefman import load_reefman_model
from lm19.spice_export import (
    SpiceFitResult,
    export_spice_from_model,
    fit_and_export_spice,
    has_a_screen_pin,
)
from lm19.tube_model_base import MODEL_WARN_NO_IG2
from lm19.tube_params import DempwolfParams, lookup_tube, tube_of_reference_model
from lm19.tube_sim import ScanGrid, load_model, quick_pentode, quick_triode
from tests._main_window import exports_of
from tests._plots import plot_manager
from tests._spice_rig import AModel, SpiceExport

CONFIG = Path(__file__).resolve().parents[1] / "config"

# one tube of each kind, checked against the files below
OWN = "12AU7"            # a set of its own
BORROWS = "6N2P"         # the set of another tube
NO_CAPS = "6N7S"         # a set of its own whose sheets print no capacitance
UNKNOWN = "no such tube"
CAPS_KEY = "caps_pF"     # the field of a set in the file


def _catalogue_tubes() -> Dict[str, Dict]:
    return json.loads((CONFIG / "tube_catalog.json").read_text(
        encoding="utf-8"))["tubes"]


def _reference_sets() -> Dict[str, Dict]:
    return json.loads((CONFIG / "tube_params.json").read_text(
        encoding="utf-8"))["tubes"]


def _lenders() -> Dict[str, str]:
    """Tube → the tube whose set stands in for it, as the catalogue file
    says: a model named after another tube of the catalogue."""
    tubes = _catalogue_tubes()
    return {key: tube["model"] for key, tube in tubes.items()
            if tube.get("model") in tubes and tube["model"] != key}


def _header(path: str) -> str:
    """The comment lines of a file, their marks taken off."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return "\n".join(line.lstrip("*; ") for line in lines
                     if line.startswith(("*", ";")))


@pytest.fixture(scope="module")
def triode() -> Tuple[object, List[Dict]]:
    return quick_triode(OWN)


class TestTheKindsOfTubes:
    """The tubes the cases below stand on are what they are taken for."""

    def test_the_sample_tubes(self) -> None:
        sets = _reference_sets()
        lenders = _lenders()
        assert OWN in sets and OWN not in lenders
        assert sets[OWN][CAPS_KEY]
        assert lenders[BORROWS] == "12AX7"
        assert NO_CAPS in sets and NO_CAPS not in lenders
        assert CAPS_KEY not in sets[NO_CAPS]


class TestTheFileAndItsResult:

    @pytest.mark.parametrize("tube, caps_of, borrowed", [
        (OWN, OWN, False), (BORROWS, "12AX7", True),
        (NO_CAPS, None, False), (UNKNOWN, None, False)])
    @pytest.mark.parametrize("model_type", [
        MODEL_TYPE_KOREN, MODEL_TYPE_DEMPWOLF])
    def test_a_fit_says_whose_capacitances_it_carries(
        self, triode, tmp_path, model_type: str, tube: str,
        caps_of: Optional[str], borrowed: bool,
    ) -> None:
        result = fit_and_export_spice(
            str(tmp_path / "x.sub"), "mine", triode[1],
            topology=TOPOLOGY_TRIODE, model_type=model_type, reference=tube)
        assert (result.caps_of, result.caps_borrowed) == (caps_of, borrowed)

    @pytest.mark.parametrize("tube", sorted(_lenders()))
    def test_a_file_of_a_borrowing_tube_says_so(
        self, triode, tmp_path, tube: str,
    ) -> None:
        """The reader of the file may have nothing else to go by."""
        lender = _lenders()[tube]
        path = str(tmp_path / "x.sub")
        pentode = _reference_sets()[lender]["topology"] == TOPOLOGY_PENTODE
        model = quick_pentode("EL84")[0] if pentode else triode[0]
        result = export_spice_from_model(path, model, tube_type="mine",
                                         reference=tube)
        assert (result.caps_of, result.caps_borrowed) == (lender, True)
        assert (f"{lender}, standing in for {tube} which has no set of its "
                "own") in _header(path)

    def test_every_lender_is_found(self) -> None:
        assert set(_lenders()) >= {BORROWS, "PCC88", "7027"}

    def test_a_file_of_a_tube_with_its_own_set_says_nothing_of_it(
        self, triode, tmp_path,
    ) -> None:
        path = str(tmp_path / "x.sub")
        result = export_spice_from_model(path, triode[0], tube_type="mine",
                                         reference=OWN)
        assert (result.caps_of, result.caps_borrowed) == (OWN, False)
        assert "standing in" not in _header(path)
        assert "Capacitances: Philips ECC82" in _header(path)

    def test_the_tube_is_looked_up_by_its_name_when_the_file_has_no_other(
        self, triode, tmp_path,
    ) -> None:
        result = export_spice_from_model(
            str(tmp_path / "x.sub"), triode[0], tube_type=BORROWS)
        assert (result.caps_of, result.caps_borrowed) == ("12AX7", True)


def _result(caps_of: Optional[str], borrowed: bool = False,
            warnings: Tuple[str, ...] = ()) -> SpiceFitResult:
    return SpiceFitResult(
        model_type=TOPOLOGY_TRIODE, algorithm=MODEL_TYPE_KOREN, params={},
        rms_error=0.1, max_error=0.2, n_points=3, path="x.sub",
        warnings=list(warnings), caps_of=caps_of, caps_borrowed=borrowed)


def _own(reference: str) -> str:
    return t("msg.Spice_caps_own", reference=reference)


def _borrowed(reference: str, tube: str) -> str:
    return "⚠ " + t("msg.Spice_caps_borrowed", reference=reference,
                         tube=tube)


def _none(tube: str) -> str:
    return "⚠ " + t("msg.Spice_caps_none", tube=tube)


class TestTheWordsOfTheWindow:

    def test_a_pentode_in_triode_connection_has_none_and_why(self) -> None:
        """The reference has them — of another connection: "none in the
        reference" would send the user looking for what is there."""
        result = _result(None)
        result.caps_pentode_only = True
        expected = "⚠ " + t("msg.Spice_caps_pentode_only", tube="EL84")
        assert spice_file_notes(result, "EL84") == [expected]
        assert spice_file_notes(result, "EL84", own_capacitances=False) == [expected]
        assert "EL84" in expected and expected != _none("EL84")

    def test_a_capacitance_the_sheet_leaves_out_is_told(self) -> None:
        result = _result("PCL86_pentode")
        result.caps_without_output = True
        missing = "⚠ " + t("msg.Spice_caps_without_output",
                               reference="PCL86_pentode")
        assert spice_file_notes(result, "PCL86P") == [_own("PCL86_pentode"), missing]
        assert spice_file_notes(result, "PCL86P", own_capacitances=False) == [missing]

    def test_one_sentence_of_the_three(self) -> None:
        assert spice_file_notes(_result("EL84"), "EL84") == [_own("EL84")]
        assert spice_file_notes(_result("12AX7", True), "6N2P") == [
            _borrowed("12AX7", "6N2P")]
        assert spice_file_notes(_result(None), "6N7S") == [_none("6N7S")]

    def test_the_names_stand_in_the_sentences(self) -> None:
        text = _borrowed("12AX7", "6N2P")
        assert "12AX7" in text and "6N2P" in text and "%{" not in text
        assert "EL84" in _own("EL84") and "6N7S" in _none("6N7S")

    def test_a_list_of_many_files_leaves_out_the_ordinary_case(self) -> None:
        assert spice_file_notes(
            _result("EL84"), "EL84", own_capacitances=False) == []
        # what departs from it stays
        assert spice_file_notes(
            _result("12AX7", True), "6N2P", own_capacitances=False) == [
                _borrowed("12AX7", "6N2P")]
        assert spice_file_notes(
            _result(None), "6N7S", own_capacitances=False) == [_none("6N7S")]

    def test_the_degradations_of_the_fit_come_first(self) -> None:
        notes = spice_file_notes(
            _result("EL84", warnings=({"code": MODEL_WARN_NO_IG2},)), "EL84")
        assert notes == [warned(t(f"model.warn_{MODEL_WARN_NO_IG2}")),
                         _own("EL84")]


def _export(monkeypatch, folder: Path, **answers) -> SpiceExport:
    """The export answered with ``pair.sub``: an EL84 has capacitances of its
    own, a 6N2P those of a 12AX7."""
    return SpiceExport(monkeypatch, folder, file="pair.sub",
                       caps={"EL84": "EL84", "6N2P": "12AX7"}, **answers)


@pytest.fixture(scope="module")
def tied() -> List[Dict]:
    """An EL84 scanned with its screen on the anode."""
    grid = ScanGrid(ua=(50.0, 300.0, 25.0), ug1=(-16.0, -4.0, 2.0),
                    ug2=None, ug2_track_ua=True)
    return [p for p in quick_pentode("EL84")[0].generate_scan(grid) if p["ia"] > 0.5]


class TestTheHeaderSaysWhereTheModelIsFrom:
    """It quoted the origin of the Koren set of the tube in every file:
    over a Dempwolf or Reefman model, and over a fit of the user's own."""

    @pytest.mark.parametrize("load, key, said", [
        (load_model, "KT88", "Koren tube.lib"),
        (load_model, "12AX7", "Koren set: curves of Reefman's TubeLib.inc ECC83"),
        (load_dempwolf_model, "12AX7", "Dempwolf & Z"),
        (load_dempwolf_model, "6L6", "Fitted to the curves of Reefman's TubeLib.inc 6L6GC"),
        (load_reefman_model, "EL34", "TubeLib.inc (ExtractModel, Reefman 2016)")])
    def test_of_a_reference_model_each_kind_its_own(
        self, tmp_path, load, key: str, said: str,
    ) -> None:
        path = str(tmp_path / "x.sub")
        export_spice_from_model(path, load(key), tube_type="mine", reference=key)
        line = next(l for l in _header(path).splitlines()
                    if l.startswith("Model of the reference: "))
        assert line.startswith(f"Model of the reference: {said}")

    def test_every_reference_model_has_an_origin(self) -> None:
        sets = _reference_sets()
        for key, entry in sets.items():
            origin = lookup_tube(key).model_sources
            assert set(origin) == {kind for kind in MODEL_TYPES if kind in entry}, key
            assert all(origin.values()), key

    def test_a_fit_to_a_measurement_has_none(self, triode, tmp_path) -> None:
        path = str(tmp_path / "x.sub")
        fit_and_export_spice(path, "mine", triode[1], topology=TOPOLOGY_TRIODE, reference=OWN)
        assert "Model of the reference" not in _header(path)
        assert _reference_sets()[OWN]["source"] not in _header(path)

    @pytest.mark.parametrize("measured", [True, False])
    def test_a_screen_current_taken_from_the_reference_is_named(
        self, tmp_path, measured: bool,
    ) -> None:
        points = [p if measured else {k: v for k, v in p.items() if k != "ig2"}
                  for p in quick_pentode("EL84")[1]]
        path = str(tmp_path / "x.sub")
        fit_and_export_spice(path, "mine", points, topology=TOPOLOGY_PENTODE, reference="EL84")
        told = "Kg2 is not fitted, no screen current was measured: it is that of the reference. "
        assert (told + _reference_sets()["EL84"]["source"] in _header(path)) != measured
        assert ("Kg2 is not fitted" in _header(path)) != measured


class TestATriodeConnectedPentode:
    """A model of three pins. Most sheets print the capacitances of the
    pentode connection only; zeros in the places of the others read as
    printed."""

    @pytest.mark.parametrize("tube, printed", [
        ("KT88", (9.3, 7.9, 17.0)),       # GEC KT88 issue 3, p. 2
        ("6SJ7", (3.4, 2.8, 11.0))])      # RCA 6SJ7 (1948), p. 1
    def test_where_the_sheet_prints_those_of_this_connection_the_file_has_them(
        self, tied, tmp_path, tube: str, printed: Tuple[float, float, float],
    ) -> None:
        path = str(tmp_path / "x.sub")
        result = fit_and_export_spice(
            path, "mine", tied, topology=TOPOLOGY_TRIODE_CONNECTED, reference=tube)
        assert result.caps_of == tube
        assert not result.caps_pentode_only and not result.caps_without_output
        ccg, cgp, ccp = printed
        text = Path(path).read_text(encoding="utf-8")
        assert f"+ CCG={ccg}P CGP={cgp}P CCP={ccp}P" in text
        assert "triode connection" in next(
            l for l in _header(path).splitlines() if l.startswith("Capacitances: "))

    def test_a_pentode_file_of_such_a_tube_has_the_others(self, tmp_path) -> None:
        path = str(tmp_path / "x.sub")
        export_spice_from_model(path, load_model("KT88"))
        text = Path(path).read_text(encoding="utf-8")
        assert "CCG1=16.0P" in text and "CCP=12.0P" in text
        assert "tetrode connection" in _header(path)

    def test_only_pentodes_have_them(self) -> None:
        tied = {key for key in _reference_sets() if lookup_tube(key).caps_tied}
        assert tied == {"KT88", "6SJ7"}
        for key in tied:
            caps = lookup_tube(key)
            assert caps.topology == TOPOLOGY_PENTODE
            # the screen adds to what the anode has to the grid and to the rest
            assert caps.caps_tied.cgp > caps.caps.cpg1
            assert caps.caps_tied.ccp > caps.caps.ccp
            assert caps.caps_tied.ccg < caps.caps.ccg1

    @pytest.mark.parametrize("model_type", [MODEL_TYPE_KOREN, MODEL_TYPE_DEMPWOLF])
    def test_the_file_has_no_capacitances_and_says_why(
        self, tied, tmp_path, model_type: str,
    ) -> None:
        path = str(tmp_path / "x.sub")
        result = fit_and_export_spice(
            path, "mine", tied, topology=TOPOLOGY_TRIODE_CONNECTED,
            model_type=model_type, reference="EL84")
        assert (result.model_type, result.caps_of) == (TOPOLOGY_TRIODE, None)
        assert result.caps_pentode_only and not result.caps_without_output
        text = Path(path).read_text(encoding="utf-8")
        assert ".SUBCKT mine A G K" in text
        assert not has_a_screen_pin(model_type, TOPOLOGY_TRIODE_CONNECTED)
        assert not any(line.startswith(("C1 ", "C2 ", "C3 ")) for line in text.splitlines())
        assert "the pentode connection only" in _header(path)
        # the grid resistor of the reference is still there
        assert "{RGI}" in text

    def test_a_dempwolf_file_describes_the_scan(self, tied, tmp_path) -> None:
        """Its equations of a triode got the numbers of a pentode fit: 14 mA
        where the scan had 122, under an RMS of 0.06 mA. What the pin of the
        anode carries is the current of the screen as well."""
        path = tmp_path / "x.sub"
        result = fit_and_export_spice(
            str(path), "mine", tied, topology=TOPOLOGY_TRIODE_CONNECTED,
            model_type=MODEL_TYPE_DEMPWOLF, reference="EL84")
        text = path.read_text(encoding="utf-8")
        numbers = {key: float(value) for key, value in re.findall(
            r"\b(MU|G|GAMMA|C|KVBT|KW)=([-+\d.eE]+)", text[text.index(".SUBCKT"):])}
        model = DempwolfModel(
            name="file", topology=TOPOLOGY_TRIODE, dempwolf=DempwolfParams(
                mu=numbers["MU"], G=numbers["G"], gamma=numbers["GAMMA"],
                C=numbers["C"], Kvb_t=numbers["KVBT"], Kw=numbers["KW"],
                Gg=0.0, xi=1.0, Cg=1.0))
        assert numbers["KW"] > 0.0          # the scan has a bend that widens
        misses = [model.ia(p["ua"], p["ug1"], 0.0) - (p["ia"] + p["ig2"]) for p in tied]
        rms = (sum(m * m for m in misses) / len(misses)) ** 0.5
        assert max(p["ia"] for p in tied) > 100.0 and max(p["ig2"] for p in tied) > 10.0
        assert rms < 1.0 and rms == pytest.approx(
            result.load_per_anode * result.rms_error, rel=0.15)


class TestTheHeaderNamesTheSheetOfTheCapacitances:

    @pytest.mark.parametrize("tube, kind, printed", [
        (OWN, TOPOLOGY_TRIODE, "Philips ECC82"),
        ("EL84", TOPOLOGY_PENTODE, "Philips EL84"),
        ("PCL86P", TOPOLOGY_PENTODE, "that of the anode to the rest is not printed")])
    def test_it_does(self, triode, tmp_path, tube: str, kind: str, printed: str) -> None:
        path = str(tmp_path / "x.sub")
        model = triode[0] if kind == TOPOLOGY_TRIODE else quick_pentode("EL84")[0]
        result = export_spice_from_model(path, model, reference=tube)
        line = next(l for l in _header(path).splitlines() if l.startswith("Capacitances: "))
        assert printed in line
        assert result.caps_without_output == (tube == "PCL86P")


class TestTheTubeOfAModel:

    @pytest.mark.parametrize("key", ["KT88", "ECL82_triode", "12AX7"])
    def test_a_reference_model_is_known_by_its_numbers(self, key: str) -> None:
        assert tube_of_reference_model(load_model(key)) == key

    @pytest.mark.parametrize("loader", [load_reefman_model, load_dempwolf_model])
    def test_of_the_other_kinds_too(self, loader) -> None:
        assert tube_of_reference_model(loader("EL34")) == "EL34"

    def test_a_fitted_one_is_of_no_reference_whatever_its_name(self) -> None:
        model = load_model("EL84")
        fitted = dataclasses.replace(
            model, koren=dataclasses.replace(model.koren, kg1=model.koren.kg1 * 1.1))
        assert fitted.name == "EL84" and tube_of_reference_model(fitted) is None
        assert tube_of_reference_model(object()) is None


POINTS = [{"ua": 100.0, "ug1": -1.0, "ia": 1.0, "series_id": sid}
          for sid in (0, 1, 2)]
# which tube each series was measured on; of series 2 it is not known
TUBES = {0: "6N2P", 1: "EL84", 2: ""}
# ... and when that lamp was made
DATES = {0: "1971-02", 1: "1962-05", 2: ""}
# how a tube was measured, and at what screen voltage (None: that of its anode)
AT_250, ON_ITS_ANODE, A_TRIODE = (TOPOLOGY_PENTODE, 250.0), (TOPOLOGY_TRIODE_CONNECTED, None), (TOPOLOGY_TRIODE, 0.0)


@pytest.mark.smoke_ui
class TestTheTubeOfTheData:
    """The selector says "SELECTED"; the series exported say their own."""

    @staticmethod
    def _run(**more) -> None:
        export_manager.export_spice(
            parent=None, points=POINTS[:1], tube_type="SELECTED",
            all_points=POINTS, tube_of=lambda sid: TUBES[sid],
            mfg_date_of=lambda sid: DATES[sid], **more)

    @pytest.mark.parametrize("sid, tube, offered", [
        (0, "6N2P", "6N2P"), (1, "EL84", "EL84"),
        (2, "SELECTED", "SELECTED")])
    def test_the_file_is_completed_for_the_tube_of_the_series(
        self, qapp, tmp_path, monkeypatch, sid: int, tube: str, offered: str,
    ) -> None:
        export = _export(monkeypatch, tmp_path, source=sid, tube_a=sid)
        self._run()
        # the subcircuit is called after the file
        assert export.named == [("pair.sub", "pair", tube)]
        assert export.offered == [offered]
        assert export.dates == [DATES[sid]]

    def test_the_window_tells_whose_the_capacitances_are(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        export = _export(monkeypatch, tmp_path, source=0, tube_a=0)
        self._run()
        assert _borrowed("12AX7", "6N2P") in export.told[0].splitlines()

    @pytest.mark.parametrize("loaded", [False, True])
    def test_each_tube_of_a_pair_has_its_own(
        self, qapp, tmp_path, monkeypatch, loaded: bool,
    ) -> None:
        export = _export(monkeypatch, tmp_path, circuit=CIRCUIT_PP,
                         source=1, tube_a=1, tube_b=0, loaded=loaded)
        self._run(series_models={0: AModel(), 1: AModel()} if loaded else {},
                  series_model_parents={})
        assert export.named == [("pair.sub", "pair", "EL84"),
                                ("pair_B.sub", "pair_B", "6N2P")]
        assert export.dates == ["1962-05", "1971-02"]
        lines = export.told[0].splitlines()
        assert lines.index(_own("EL84")) < lines.index(
            _borrowed("12AX7", "6N2P"))

    @pytest.mark.parametrize("a, b, drawn", [
        (AT_250, AT_250, True), (AT_250, (TOPOLOGY_PENTODE, 150.0), False), (AT_250, ON_ITS_ANODE, False),
        (AT_250, A_TRIODE, False), (ON_ITS_ANODE, A_TRIODE, True)])
    def test_two_tubes_whose_screens_were_fed_apart_have_no_schematic(
        self, qapp, tmp_path, monkeypatch, a: Tuple[str, Optional[float]], b: Tuple[str, Optional[float]], drawn: bool,
    ) -> None:
        """Written without a word, the file of a pentode stood behind the symbol
        of a triode: LTspice does not start such a one. (That of a pentode on
        its anode has the three pins of a triode.)"""
        measured = {1: a, 0: b}
        points = [dict(p, ug2=p["ua"] if screen is None else screen, ig2=0.2, series_id=sid)
                  for sid, (_mode, screen) in measured.items() for p in
                  ({"ua": ua, "ug1": -1.0, "ia": 1.0} for ua in (50.0, 100.0, 200.0))]
        export = _export(monkeypatch, tmp_path, circuit=CIRCUIT_PP, source=1, tube_a=1, tube_b=0, amp_schematic=True)
        if not drawn:
            # (nobody is asked about a file that is not going to be written)
            schematic_beside(str(tmp_path / "pair.sub"), "pair", CIRCUIT_PP).write_text("mine", encoding="utf-8")
        export_manager.export_spice(
            parent=None, points=points, tube_type="EL84", all_points=points, tube_of=lambda _sid: "EL84",
            mfg_date_of=lambda _sid: "", topology_of=lambda sid: measured[sid][0])
        assert [name for name, _tube, _type in export.named] == ["pair.sub", "pair_B.sub"]
        assert len(export.stages) == int(drawn)
        assert (t("msg.Spice_pair_screens_apart", screen_a="", screen_b="").split("(")[0] in export.told[0]) is not drawn

    @pytest.mark.parametrize("as_it_is", [False, True])
    def test_a_model_of_a_pentode_brings_its_pin_with_it(
            self, qapp, tmp_path, monkeypatch, as_it_is: bool) -> None:
        """Laid over a scan in triode connection and taken as it is: beside a
        triode the file of a fit has the pins of the other, and its has not."""
        points = [{"ua": ua, "ug1": -1.0, "ug2": ua * on_its_anode, "ia": 1.0, "ig2": 0.2, "series_id": sid}
                  for sid, on_its_anode in ((1, True), (0, False)) for ua in (50.0, 100.0, 200.0)]
        export = _export(monkeypatch, tmp_path, circuit=CIRCUIT_PP, source=1, tube_a=1, tube_b=0, amp_schematic=True,
                         loaded=as_it_is)
        export_manager.export_spice(
            parent=None, points=points, tube_type="EL84", all_points=points, tube_of=lambda _sid: "EL84",
            mfg_date_of=lambda _sid: "", topology_of={1: TOPOLOGY_TRIODE_CONNECTED, 0: TOPOLOGY_TRIODE}.get,
            series_models={5: load_model("EL84"), 6: load_model("12AU7")}, series_model_parents={5: 1, 6: 0})
        assert len(export.stages) == (not as_it_is)
        assert len(export.as_is) == 2 * as_it_is

    def test_a_resistor_in_the_screen_does_not_set_them_apart(self, qapp, tmp_path, monkeypatch) -> None:
        """Two tubes scanned at levels of their own, 200 V among those of both:
        looked for at the 250 V that feed the resistor, every level of a scan was
        that of its tube, and the pair the panel shows had no schematic."""
        points = [{"ua": ua, "ug1": -1.0, "ug2": ug2, "ia": 1.0, "ig2": 0.2, "series_id": sid}
                  for sid, levels in ((1, (100.0, 200.0, 300.0)), (0, (125.0, 200.0)))
                  for ug2 in levels for ua in (50.0, 100.0, 200.0)]
        export = _export(monkeypatch, tmp_path, circuit=CIRCUIT_PP, source=1, tube_a=1, tube_b=0, amp_schematic=True)
        stage = export_manager.amp_schematic_params(AmpParams(
            circuit=CIRCUIT_PP, ub=250.0, ug2_filter=200.0, screen_resistor=1.0))
        assert (stage.ug2, stage.measured_at) == (250.0, 200.0)
        export_manager.export_spice(
            parent=None, points=points, tube_type="EL84", all_points=points, tube_of=lambda _sid: "EL84",
            mfg_date_of=lambda _sid: "", topology_of=lambda _sid: TOPOLOGY_PENTODE, amp_params=stage)
        assert len(export.stages) == 1

    def test_a_reference_model_written_as_it_is_is_of_its_own_tube(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        """A KT88 laid over the scan of an EL84 for comparison: the file is
        a KT88 with the capacitances of a KT88."""
        export = _export(monkeypatch, tmp_path, circuit=CIRCUIT_PP,
                         source=1, tube_a=1, tube_b=0, loaded=True)
        self._run(series_models={5: load_model("KT88"), 6: AModel()},
                  series_model_parents={5: 1, 6: 0})
        assert export.named == [("pair.sub", "pair", "KT88"),
                                ("pair_B.sub", "pair_B", "6N2P")]
        assert export.offered == ["KT88"]
        # a type was not made in May 1962
        assert export.dates == ["", "1971-02"]

    def test_a_fit_beside_a_reference_model_is_of_the_data(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        export = _export(monkeypatch, tmp_path, source=1, tube_a=1)
        self._run(series_models={5: load_model("KT88")}, series_model_parents={5: 1})
        assert export.named == [("pair.sub", "pair", "EL84")]

    def test_without_the_question_it_is_the_tube_given(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        """The Compare tab exports one measurement and names its tube."""
        export = _export(monkeypatch, tmp_path)
        export_manager.export_spice(
            parent=None, points=POINTS[:1], tube_type="EL84", mfg_date="1960-01")
        assert export.named == [("pair.sub", "pair", "EL84")]
        assert export.dates == ["1960-01"]

    def test_the_main_window_asks_the_plots(self, monkeypatch) -> None:
        """The scan on the plots was taken on one tube, the selector
        already stands on another."""
        seen: Dict[str, object] = {}
        monkeypatch.setattr(plots_export, "export_spice",
                            lambda **kwargs: seen.update(kwargs))
        manager = plot_manager(points=[dict(POINTS[1], lamp_type="EL84")],
                               series_model_parents={7: 1}, scan_tube_type="6N2P",
                               series_list=lambda: {})
        exports = exports_of(manager, chosen_tube=lambda: "SELECTED")
        exports.spice()
        tube_of = seen["tube_of"]
        # the scan, a measurement from Compare, the model fitted to it
        assert [tube_of(sid) for sid in (0, 1, 7)] == [
            "6N2P", "EL84", "EL84"]
        assert seen["mfg_date_of"] == exports._records.mfg_date_of
        assert "mfg_date" not in seen       # the date of the lamp on the panel


@pytest.mark.smoke_ui
class TestSeveralFilesAtOnce:
    """Compare → Export → SPICE → "separately": what departs from the
    ordinary is told with the name of its file."""

    @pytest.fixture
    def compare(self, qapp):
        tab = CompareTab()
        yield tab
        tab.close()

    def test_only_the_files_to_speak_of_are_named(
        self, compare, triode, tmp_path, monkeypatch,
    ) -> None:
        told: List[str] = []
        monkeypatch.setattr(export_manager.SpiceModelDialog, "exec",
                            lambda dialog: QDialog.DialogCode.Accepted)
        monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                            lambda *args, **kwargs: str(tmp_path))
        monkeypatch.setattr(QMessageBox, "information",
                            lambda parent, title, text: told.append(text))
        compare.exports._spice_of_each([
            {"points": triode[1], "lamp_type": tube, "lamp_id": "L1",
             "data": {"topology": TOPOLOGY_TRIODE}}
            for tube in (OWN, BORROWS, NO_CAPS)])
        written = sorted(p.name for p in tmp_path.glob("*.sub"))
        assert written == ["12AU7_L1.sub", "6N2P_L1.sub", "6N7S_L1.sub"]
        lines = told[0].splitlines()
        assert lines[0] == t("compare.Export_batch_done", count=3,
                             path=str(tmp_path))
        assert f"6N2P_L1.sub: {_borrowed('12AX7', '6N2P')}" in lines
        assert f"6N7S_L1.sub: {_none('6N7S')}" in lines
        assert not any(line.startswith("12AU7_L1.sub") for line in lines)

    @pytest.mark.parametrize("dates, written", [
        (("1962-05", "1962-05"), "1962-05"),
        (("1962-05", "1971-02"), ""), (("1962-05", ""), ""), (("", "1962-05"), "")])
    def test_a_merged_file_has_the_date_its_lamps_share(
        self, compare, monkeypatch, dates: Tuple[str, str], written: str,
    ) -> None:
        """It had the one of the first lamp ticked."""
        seen: List[Dict] = []
        monkeypatch.setattr("app.compare_exports.export_spice",
                            lambda **kwargs: seen.append(kwargs))
        monkeypatch.setattr(compare.exports, "_ask_multi_mode", lambda *args: "combined")
        monkeypatch.setattr(compare.rows, "ticked", lambda: [
            {"points": [dict(POINTS[0], ia=float(n))], "lamp_type": OWN, "lamp_id": f"L{n}",
             "mfg_date": date, "data": {"topology": TOPOLOGY_TRIODE}}
            for n, date in enumerate(dates, start=1)])
        compare.exports.spice()
        assert [call["mfg_date"] for call in seen] == [written]
        assert [p["ia"] for p in seen[0]["points"]] == [1.0, 2.0]
        assert seen[0]["tube_type"] == OWN

    def test_the_file_of_one_lamp_has_its_date(self, compare, monkeypatch) -> None:
        seen: List[Dict] = []
        monkeypatch.setattr("app.compare_exports.export_spice", lambda **kwargs: seen.append(kwargs))
        monkeypatch.setattr(compare.rows, "ticked", lambda: [
            {"points": POINTS, "lamp_type": OWN, "lamp_id": "L1", "mfg_date": "1962-05",
             "data": {"topology": TOPOLOGY_TRIODE}}])
        compare.exports.spice()
        assert [(call["mfg_date"], call["tube_type"], call["points"]) for call in seen] == [("1962-05", OWN, POINTS)]

    def test_two_lamps_of_one_type_can_stand_in_one_schematic(
        self, compare, triode, tmp_path, monkeypatch,
    ) -> None:
        """Every file of an EL84 was a ``.SUBCKT EL84``: LTspice takes one
        definition of a name."""
        monkeypatch.setattr(export_manager.SpiceModelDialog, "exec",
                            lambda dialog: QDialog.DialogCode.Accepted)
        monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                            lambda *args, **kwargs: str(tmp_path))
        monkeypatch.setattr(QMessageBox, "information", lambda *args: None)
        compare.exports._spice_of_each([
            {"points": triode[1], "lamp_type": OWN, "lamp_id": lamp,
             "data": {"topology": TOPOLOGY_TRIODE}} for lamp in ("L1", "L1", "L2")])
        texts = [p.read_text(encoding="utf-8") for p in sorted(tmp_path.glob("*.sub"))]
        names = [re.search(r"^\.SUBCKT (\S+) A G K", text, re.M).group(1) for text in texts]
        assert len(names) == len(set(names)) == 3
        assert {"12AU7_L1", "12AU7_L2"} < set(names)
        # the reference is asked for the tube, not for the name of the file
        assert all("Capacitances: Philips ECC82" in text for text in texts)


class TestAPentodeFile:

    # three screen levels: a Reefman fit needs as many
    GRID = ScanGrid(ua=(50.0, 300.0, 50.0), ug1=(-10.0, -2.0, 2.0),
                    ug2=(150.0, 250.0, 50.0))

    @pytest.mark.parametrize("model_type", [
        MODEL_TYPE_KOREN, MODEL_TYPE_REEFMAN])
    def test_a_fit_says_whose_capacitances_it_carries(
        self, tmp_path, model_type: str,
    ) -> None:
        points = quick_pentode("EL84")[0].generate_scan(self.GRID)
        result = fit_and_export_spice(
            str(tmp_path / "x.sub"), "mine", points,
            topology=TOPOLOGY_PENTODE, model_type=model_type,
            reference="7027")
        assert (result.caps_of, result.caps_borrowed) == ("6L6", True)

    def test_a_pentode_of_its_own_set_and_a_borrowing_one(
        self, tmp_path,
    ) -> None:
        model = quick_pentode("EL84")[0]
        own = export_spice_from_model(
            str(tmp_path / "a.sub"), model, reference="EL84")
        lent = export_spice_from_model(
            str(tmp_path / "b.sub"), model, reference="7027")
        assert (own.model_type, own.caps_of, own.caps_borrowed) == (
            TOPOLOGY_PENTODE, "EL84", False)
        assert (lent.caps_of, lent.caps_borrowed) == ("6L6", True)
