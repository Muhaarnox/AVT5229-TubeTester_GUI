"""The picker window in the simulator window and in the model dialog.

Each host offers only what its own list can take — the simulator the types
it has (``SimulatorSession.available_types()``), the model dialog the tubes
with a reference model of the model type chosen (``list_all_tubes``) — and
a choice goes the host's usual way. The rows are the shipped data, with the
user's stores pointed at an empty folder.
"""
from __future__ import annotations

from typing import List

import pytest

import lm19.health_measurements as health_store
import lm19.measurements as measurement_store
from app.model_dialog import ModelDialog
from app.simulator_panel import OCCUPANT_TUBE, SimulatorPanel
from app.tube_browser import load_reference_data
from app.tube_picker import TubePickerDialog, TubeSelectorCombo
from lm19.config import find_lamp, load_lamps
from lm19.constants import MODEL_TYPE_DEMPWOLF, MODEL_TYPE_KOREN, MODEL_TYPE_REEFMAN
from lm19.simulator.session import SimulatorSession
from lm19.tube_model_base import list_all_tubes
from tests.test_tube_picker import _drive

pytestmark = pytest.mark.usefixtures("qapp")


POINTS = [{"ua": 100.0, "ug1": -2.0, "ia": 5.0, "ug2": 100.0, "ig2": 0.5},
          {"ua": 200.0, "ug1": -2.0, "ia": 12.0, "ug2": 200.0, "ig2": 1.1}]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    stores = tmp_path_factory.mktemp("stores")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(measurement_store, "_root", lambda: stores)
        patch.setattr(health_store, "_root", lambda: stores)
        return load_reference_data(load_lamps())


class TestTheSimulatorWindow:
    @pytest.fixture()
    def panel(self, data):
        session = SimulatorSession()
        widget = SimulatorPanel(None, session)
        widget.tube_combo.set_data_loader(lambda: data)
        yield widget, session
        widget.close()

    def test_the_window_offers_exactly_the_types_the_simulator_has(self, panel, data):
        # the rows a model is known for, each as the tube it is
        widget, session = panel
        combo = widget.tube_combo
        assert isinstance(combo, TubeSelectorCombo)
        offered = combo.restriction_for(data)
        assert offered == set(session.available_types())
        assert offered == {r.key for r in data.records if r.model is not None}

    @pytest.mark.parametrize("row", ["6N2P", "PCC88", "ECC83"])
    def test_the_tube_of_the_row_is_put_in_and_meets_its_card(
            self, panel, row, monkeypatch):
        """6N2P and ECC83 share a reference set and not the heater."""
        widget, session = panel
        _drive(monkeypatch, choose=row, seen=[])
        widget.tube_combo.showPopup()
        widget.occupant_combo.setCurrentIndex(
            widget.occupant_combo.findData(OCCUPANT_TUBE))
        session.open_port()
        widget.insert_btn.click()
        assert session.tube_type == row
        card = find_lamp(load_lamps(), row)
        ia, _ig2 = session.device.occupant.currents(
            ua=card.ua, ug1=card.ug1, ug2=card.ug2, uh=card.uh, ih=card.ih)
        assert ia == pytest.approx(card.ia, rel=0.25)

    def test_a_tube_a_script_put_in_under_the_name_of_a_set_is_shown(self, data):
        session = SimulatorSession()
        session.insert("12AX7")
        widget = SimulatorPanel(None, session)
        assert widget.tube_combo.currentData() == "12AX7"
        widget.close()

    def test_a_choice_brings_the_models_of_its_type(self, panel, data, monkeypatch):
        widget, session = panel
        combo = widget.tube_combo
        current = combo.currentData()
        target = next(t for t in session.available_types()
                      if t != current and session.models_for(t) != session.models_for(current))
        _drive(monkeypatch, choose=target, seen=[])
        combo.showPopup()
        assert combo.currentData() == target
        offered = [widget.model_combo.itemData(i) for i in range(1, widget.model_combo.count())]
        assert offered == list(session.models_for(target))

    def test_cancel_keeps_the_type(self, panel, monkeypatch):
        widget, _session = panel
        before = widget.tube_combo.currentData()
        _drive(monkeypatch, choose=None, seen=[])
        widget.tube_combo.showPopup()
        assert widget.tube_combo.currentData() == before


class TestTheModelDialog:
    @pytest.fixture()
    def dialog(self, data):
        widget = ModelDialog(points=list(POINTS), is_triode=False)
        widget.tube_combo.set_data_loader(lambda: data)
        widget.ref_radio.setChecked(True)
        yield widget
        widget.close()

    @staticmethod
    def _use(dialog: ModelDialog, model_type: str) -> None:
        index = dialog.model_type_combo.findData(model_type)
        assert index >= 0, model_type
        dialog.model_type_combo.setCurrentIndex(index)

    @pytest.mark.parametrize("model_type",
                             [MODEL_TYPE_KOREN, MODEL_TYPE_REEFMAN, MODEL_TYPE_DEMPWOLF])
    def test_the_window_offers_exactly_the_tubes_with_this_kind_of_model(
            self, dialog, data, model_type):
        self._use(dialog, model_type)
        offered = dialog.tube_combo.restriction_for(data)
        models = {r.model for r in data.records if r.key in offered}
        assert models == set(list_all_tubes(model_type))

    def test_another_name_of_a_tube_finds_its_model_and_the_list_gets_the_model(
            self, dialog, monkeypatch):
        self._use(dialog, MODEL_TYPE_KOREN)
        combo = dialog.tube_combo
        combo.setCurrentIndex(next(i for i in range(combo.count())
                                   if combo.itemText(i) != "12AX7"))
        seen: List[TubePickerDialog] = []
        _drive(monkeypatch, choose="ECC83", seen=seen)
        combo.showPopup()
        assert seen[0].chosen() == "12AX7"
        assert combo.currentText() == "12AX7"

    def test_the_window_opens_at_a_row_of_the_current_model(self, dialog, monkeypatch):
        self._use(dialog, MODEL_TYPE_KOREN)
        dialog.tube_combo.setCurrentIndex(dialog.tube_combo.findText("12AX7"))
        seen: List[TubePickerDialog] = []
        _drive(monkeypatch, choose=None, seen=seen)
        dialog.tube_combo.showPopup()
        opened = seen[0].opened_at
        assert seen[0].browser.record(opened).model == "12AX7"

    def test_the_window_opens_at_the_row_of_a_model_of_one_section(self, dialog, monkeypatch):
        # the model of the pentode of ECL82 is no row's type: its row is the
        # tester entry that uses it
        self._use(dialog, MODEL_TYPE_KOREN)
        index = dialog.tube_combo.findText("ECL82_pentode")
        assert index >= 0
        dialog.tube_combo.setCurrentIndex(index)
        seen: List[TubePickerDialog] = []
        _drive(monkeypatch, choose=None, seen=seen)
        dialog.tube_combo.showPopup()
        assert seen[0].opened_at == "ECL82P"

    def test_the_offer_follows_the_model_type(self, dialog, data):
        self._use(dialog, MODEL_TYPE_KOREN)
        koren = dialog.tube_combo.restriction_for(data)
        self._use(dialog, MODEL_TYPE_DEMPWOLF)
        dempwolf = dialog.tube_combo.restriction_for(data)
        assert koren != dempwolf
        assert {r.model for r in data.records if r.key in dempwolf} == set(
            list_all_tubes(MODEL_TYPE_DEMPWOLF))
