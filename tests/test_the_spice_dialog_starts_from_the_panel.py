"""The SPICE dialog starts from the stage of the amplifier panel.

It opened on the resistive stage whatever stood on the panel, and the resistor
in the cathode of that stage was a typical one: a pair, a follower or a
transformer stage went out as a resistive stage at a bias nobody had set,
without a word. The model the panel computes with could be written only when
its own curves were picked as the source — and for a tube without a screen of
its own a fitter was offered that refused once the file had been named.
"""
from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pytest
from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox

import app.export_manager as export_manager
from app.exports.spice_dialog import SpiceExportDialog, SpiceModelDialog
from app.main_window import MainWindow
from i18n_setup import t
from lm19.amplifier.constants import CIRCUIT_PP, CIRCUIT_SE, CIRCUIT_SE_XFMR, CIRCUITS
from lm19.constants import (
    MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_KOREN,
    MODEL_TYPE_REEFMAN,
    SOURCE_MEASUREMENTS,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.ltspice_raw import LTSPICE_EXE, get_variable, parse_raw
from lm19.tube_sim import quick_pentode
from tests._fixtures import LawTriode, make_triode_points
from tests._main_window import trigger_menu_action

pytestmark = [pytest.mark.smoke_ui]

# ── module local constants ──
# a stage of the triode, clear of any default of the panel or of the export
UB, RA, BIAS, SWING = 230.0, 22.0, -5.5, 2.0
SCAN, SHOWN, FITTED = 0, 1, 7
LTSPICE_TIMEOUT_S = 60


def _stand(window: MainWindow, points: Dict[int, List[Dict]],
           models: Optional[Dict[int, int]] = None, tube: str = "ECC82",
           **stage: float) -> None:
    """These series on the plots, a model for each of ``models`` (the series
    of the model → the series it was fitted to), ``stage`` on the panel."""
    plots, panel = window.plot_mgr, window.amp_control_panel
    plots.points = [dict(p, series_id=sid, lamp_type=tube) for sid in points for p in points[sid]]
    plots.series_labels = {sid: f"series {sid}" for sid in points if sid != SCAN}
    plots.scan_tube_type = tube if SCAN in points else ""
    plots.series_models = {sid: LawTriode() for sid in models or {}}
    plots.series_model_parents = dict(models or {})
    with QSignalBlocker(panel):
        for name, value in stage.items():
            getattr(panel, f"{name}_spin").setValue(value)
    plots.refresh_lamp_combos()
    plots.refresh_ug2_combos(plots.points)
    plots._update_amplifier_tab()


def _choose_the_circuit(window: MainWindow, circuit: str) -> None:
    combo = window.amp_control_panel.circuit_combo
    combo.setCurrentIndex(combo.findData(circuit))


@pytest.fixture
def export(window: MainWindow, monkeypatch: pytest.MonkeyPatch,
           tmp_path: Path) -> Callable[..., SpiceExportDialog]:
    """File → SPICE export, the dialog answered by ``user``; the dialog."""
    said: List[str] = []
    monkeypatch.setattr(QMessageBox, "information",
                        lambda _parent, _title, text: said.append(text))
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *_a: (str(tmp_path / "tube.sub"), ""))

    def press(user: Callable[[SpiceExportDialog], None] = lambda _dialog: None,
              accept: bool = False) -> SpiceExportDialog:
        opened: List[SpiceExportDialog] = []

        def answered(dialog: SpiceExportDialog) -> int:
            opened.append(dialog)
            user(dialog)
            return int(QDialog.DialogCode.Accepted if accept else QDialog.DialogCode.Rejected)

        monkeypatch.setattr(SpiceExportDialog, "exec", answered)
        assert trigger_menu_action(window.menuBar(), t("msg.Spice_export"))
        return opened[0]

    return press


def _value(asc: str, name: str) -> str:
    """The value of a part of a schematic."""
    return re.search(rf"SYMATTR InstName {name}\nSYMATTR Value (\S+)", asc).group(1)


def _draw(circuit: Optional[str] = None) -> Callable[[SpiceExportDialog], None]:
    def ask(dialog: SpiceExportDialog) -> None:
        dialog.cb_test_schematic.setChecked(False)
        dialog.cb_amp_schematic.setChecked(True)
        if circuit is not None:
            dialog.amp_circuit_combo.setCurrentIndex(dialog.amp_circuit_combo.findData(circuit))
    return ask


class TestTheCircuit:

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_is_that_of_the_panel(self, window: MainWindow, export, circuit: str) -> None:
        _stand(window, {SCAN: make_triode_points()}, ub=UB, ra=RA, ug1=BIAS, swing=SWING)
        _choose_the_circuit(window, circuit)
        assert export().amp_circuit == circuit

    def test_no_stage_to_start_from_is_the_resistive_one(self, qapp) -> None:
        assert SpiceExportDialog(series_labels={}).amp_circuit == CIRCUIT_SE

    @pytest.mark.parametrize("speaker, lowest_hz", [("4", 10.0), ("16", 40.0)])
    def test_its_transformer_is_the_one_asked_for(
            self, window: MainWindow, export, tmp_path: Path, speaker: str, lowest_hz: float) -> None:
        """The winding is as large as its load asks at the lowest frequency."""
        _stand(window, {SCAN: make_triode_points()}, ub=UB, ra=RA, ug1=BIAS, swing=SWING)

        def ask(dialog: SpiceExportDialog) -> None:
            _draw(CIRCUIT_SE_XFMR)(dialog)
            dialog.rload_combo.setCurrentIndex(dialog.rload_combo.findData(speaker))
            dialog.flow_spin.setValue(lowest_hz)

        export(ask, accept=True)
        asc = (tmp_path / "tube_se_xfmr.asc").read_text(encoding="utf-8")
        assert _value(asc, "Rload") == speaker
        assert float(_value(asc, "L1")) == pytest.approx(RA * 1000.0 / (2.0 * math.pi * lowest_hz), rel=0.01)


class TestTheResistiveStage:

    @staticmethod
    def _told(window: MainWindow) -> str:
        """The resistor the panel names for the bias, ohms."""
        return re.search(r"Rk=(\d+)", window.amp_control_panel.results_label.text()).group(1)

    def test_is_biased_as_the_panel_says(self, window: MainWindow, export, tmp_path: Path) -> None:
        """The supply of the analysis is counted from the cathode: with a
        resistor under it the one in the schematic is higher by the bias."""
        _stand(window, {SCAN: make_triode_points()}, ub=UB, ra=RA, ug1=BIAS, swing=SWING)
        export(_draw(), accept=True)
        asc = (tmp_path / "tube_amp.asc").read_text(encoding="utf-8")
        assert round(float(_value(asc, "Rk"))) == int(self._told(window)) > 100
        assert float(_value(asc, "V1")) == pytest.approx(UB - BIAS)
        assert _value(asc, "Ra") == f"{RA}k"
        assert f"higher by the {-BIAS:g}V" in asc

    def test_chosen_beside_a_pair_is_biased_as_itself(
            self, window: MainWindow, export, tmp_path: Path) -> None:
        """... not by the current of the tubes of the pair."""
        _stand(window, {SCAN: make_triode_points()}, ub=UB, ra=RA, ug1=BIAS, swing=SWING)
        alone = self._told(window)
        _choose_the_circuit(window, CIRCUIT_PP)
        export(_draw(CIRCUIT_SE), accept=True)
        asc = (tmp_path / "tube_amp.asc").read_text(encoding="utf-8")
        assert round(float(_value(asc, "Rk"))) == int(alone)

    def test_without_a_rest_point_has_a_typical_resistor(
            self, window: MainWindow, export, tmp_path: Path) -> None:
        """... and supplies as they were set: nobody knows what stands across
        a resistor that was not found for them."""
        _stand(window, {SCAN: make_triode_points()}, ub=UB, ra=RA, ug1=-40.0, swing=SWING)
        export(_draw(), accept=True)
        asc = (tmp_path / "tube_amp.asc").read_text(encoding="utf-8")
        assert (_value(asc, "Rk"), float(_value(asc, "V1"))) == ("1.5k", UB)

    @pytest.mark.ltspice
    @pytest.mark.skipif(not Path(LTSPICE_EXE).exists(), reason="needs LTspice")
    @pytest.mark.timeout(LTSPICE_TIMEOUT_S + 10)
    def test_rests_in_ltspice_where_the_panel_says(
            self, window: MainWindow, export, tmp_path: Path) -> None:
        """A pentode: its screen is fed from the cathode in the analysis as
        well, and the resistor carries the current of both."""
        model, points = quick_pentode("EL84")
        _stand(window, {SCAN: points}, tube="EL84", ub=250.0, ra=2.5, ug1=-7.3, swing=SWING)
        plots = window.plot_mgr
        plots.series_models, plots.series_model_parents = {FITTED: model}, {FITTED: SCAN}
        plots._update_amplifier_tab()

        def as_it_is(dialog: SpiceExportDialog) -> None:
            _draw()(dialog)
            dialog.cb_use_loaded.setChecked(True)

        export(as_it_is, accept=True)
        subprocess.run([LTSPICE_EXE, "-b", str(tmp_path / "tube_amp.asc")],
                       capture_output=True, timeout=LTSPICE_TIMEOUT_S)
        run = parse_raw(str(tmp_path / "tube_amp.raw"))
        # the tube rests with its grid at ground, and the grid goes to both
        # sides of that in steps of half a volt
        grid, current = run["data"][:, 0], np.abs(get_variable(run, "I(Ra)")) * 1000.0
        assert grid.min() < -1.0 and grid.max() > 1.0 and np.all(np.diff(grid) > 0.0)
        simulated = float(np.interp(0.0, grid, current))
        analysed = window.amplifier.result.per_source[SOURCE_MEASUREMENTS].dist["ia_0"]
        assert analysed > 30.0
        assert simulated == pytest.approx(analysed, rel=0.01)


class TestTheModelOfTheSource:
    """"Export the loaded model" is there for a series a model was fitted to,
    not only for the curves the model has left on the plots."""

    def test_is_offered_with_its_curves_gone(self, window: MainWindow, export) -> None:
        """A model of the scan stays when others are shown from Compare; its
        own curves do not."""
        _stand(window, {SCAN: make_triode_points(), SHOWN: make_triode_points(n_ug1=5)}, {FITTED: SCAN})
        dialog = export()
        assert dialog.source_sid() == SCAN and dialog.cb_use_loaded.isEnabled()
        dialog.pp_tube_a_combo.setCurrentIndex(dialog.pp_tube_a_combo.findData(SHOWN))
        assert not dialog.cb_use_loaded.isEnabled()     # nobody fitted that one

    def test_is_offered_beside_its_curves(self, window: MainWindow, export) -> None:
        _stand(window, {SHOWN: make_triode_points(), FITTED: make_triode_points(n_ug1=5)}, {FITTED: SHOWN})
        dialog = export()
        assert dialog.source_sid() == SHOWN and dialog.cb_use_loaded.isEnabled()


class TestTheSecondTubeOfAPair:

    @pytest.mark.parametrize("source, others", [(SCAN, [SHOWN]), (FITTED, [SHOWN]), (SHOWN, [SCAN, FITTED])])
    def test_is_no_model_of_the_first(self, window: MainWindow, export, source: int, others: List[int]) -> None:
        """A tube makes no pair with itself, nor with a model of itself: it
        was offered one."""
        points = make_triode_points()
        _stand(window, {SCAN: points, SHOWN: points, FITTED: points}, {FITTED: SCAN})
        offered: List[Optional[int]] = []

        def ask(dialog: SpiceExportDialog) -> None:
            dialog.pp_tube_a_combo.setCurrentIndex(dialog.pp_tube_a_combo.findData(source))
            offered.extend(dialog.pp_tube_b_combo.itemData(row) for row in range(dialog.pp_tube_b_combo.count()))

        export(ask)
        assert offered == [None, *others]

    def test_a_model_of_the_reference_is_a_tube_of_its_own(self, window: MainWindow, export,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
        """... whatever measurement it was laid over."""
        points = make_triode_points()
        _stand(window, {SCAN: points, FITTED: points}, {FITTED: SCAN})
        monkeypatch.setattr("app.exports.spice.tube_of_reference_model", lambda model: "ECC83" if model else None)
        offered: List[Optional[int]] = []
        export(lambda dialog: offered.extend(
            dialog.pp_tube_b_combo.itemData(row) for row in range(dialog.pp_tube_b_combo.count())))
        assert offered == [None, FITTED]


class TestTheFitters:

    MODES = {SCAN: TOPOLOGY_TRIODE, SHOWN: TOPOLOGY_TRIODE_CONNECTED, 2: TOPOLOGY_PENTODE}

    @staticmethod
    def _taken(dialog: QDialog) -> Dict[str, bool]:
        return {radio._model_key: radio.isEnabled() for radio in dialog._model_radios}

    @pytest.fixture
    def dialog(self, monkeypatch: pytest.MonkeyPatch, qapp) -> SpiceExportDialog:
        """The dialog of an export of three series, each in a mode of its own."""
        opened: List[SpiceExportDialog] = []
        monkeypatch.setattr(SpiceExportDialog, "exec",
                            lambda dialog: opened.append(dialog) or int(QDialog.DialogCode.Rejected))
        export_manager.export_spice(
            None, make_triode_points(), "T1", series_labels={sid: str(sid) for sid in self.MODES},
            all_points=make_triode_points(), topology_of=self.MODES.__getitem__)
        return opened[0]

    @pytest.mark.parametrize("sid", MODES)
    def test_are_those_that_take_the_tube(self, dialog: SpiceExportDialog, sid: int) -> None:
        dialog.pp_tube_a_combo.setCurrentIndex(dialog.pp_tube_a_combo.findData(sid))
        own_screen = self.MODES[sid] == TOPOLOGY_PENTODE
        assert self._taken(dialog) == {
            MODEL_TYPE_KOREN: True, MODEL_TYPE_DEMPWOLF: True, MODEL_TYPE_REEFMAN: own_screen}
        why = dialog._model_radios[-1].toolTip()
        assert (why == t("model.err_needs_a_screen")) is not own_screen

    def test_the_one_chosen_goes_with_the_tube_it_took(self, dialog: SpiceExportDialog) -> None:
        dialog.pp_tube_a_combo.setCurrentIndex(dialog.pp_tube_a_combo.findData(2))
        dialog._model_radios[-1].setChecked(True)
        assert dialog.model_type == MODEL_TYPE_REEFMAN
        dialog.pp_tube_a_combo.setCurrentIndex(dialog.pp_tube_a_combo.findData(SCAN))
        assert dialog.model_type == MODEL_TYPE_KOREN

    def test_of_a_pair_they_take_both_tubes(self, dialog: SpiceExportDialog) -> None:
        dialog.pp_tube_a_combo.setCurrentIndex(dialog.pp_tube_a_combo.findData(2))
        dialog.pp_tube_b_combo.setCurrentIndex(dialog.pp_tube_b_combo.findData(SCAN))
        assert self._taken(dialog)[MODEL_TYPE_REEFMAN]          # one tube is drawn
        dialog.amp_circuit_combo.setCurrentIndex(dialog.amp_circuit_combo.findData(CIRCUIT_PP))
        assert not self._taken(dialog)[MODEL_TYPE_REEFMAN]

    @pytest.mark.parametrize("own_screen", [True, False])
    def test_of_several_measurements(self, qapp, own_screen: bool) -> None:
        dialog = SpiceModelDialog(None, own_screen)
        assert self._taken(dialog)[MODEL_TYPE_REEFMAN] is own_screen
        assert dialog.model_type == MODEL_TYPE_KOREN

    @pytest.mark.parametrize("modes, own_screen", [
        ((TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED), False),
        ((TOPOLOGY_TRIODE, TOPOLOGY_PENTODE), True)])
    def test_compare_says_what_it_exports(
            self, window: MainWindow, monkeypatch, modes, own_screen: bool) -> None:
        asked: List[bool] = []
        monkeypatch.setattr(export_manager, "ask_spice_model",
                            lambda _parent, own_screen: asked.append(own_screen))
        entries = [{"lamp_type": "T1", "points": make_triode_points(n_ug1=3), "data": {"scan": {"ug2_mode": mode}}}
                   for mode in modes]
        window.compare_tab.exports._spice_of_each(entries)
        assert asked == [own_screen]
