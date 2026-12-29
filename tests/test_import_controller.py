"""Tests for ImportController."""

from unittest.mock import MagicMock

import pytest
from PySide6.QtWidgets import QFileDialog

from app import import_controller
from app.import_controller import ImportController, _Format
from app.import_dialog import CsvImportDialog, ImportMetaDialog
from i18n_setup import t
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
)
from lm19.import_helpers import Taken
from tests._tube_fixtures import lamp

# when the measurements of the files were taken
TAKEN = Taken("2021-05-04T12:30:15")


class TestImportDefaults:
    """What the dialog opens with, by the name of the file and the cards."""

    CARDS = [lamp("EL34", socket="A", uh=6.3), lamp("ECC83", socket="G", topology=TOPOLOGY_TRIODE, uh=12.6)]

    def _defaults(self, stem, **guessed):
        controller = ImportController(None, None, None, lambda: self.CARDS)
        return controller._import_defaults_from_stem(stem, **guessed)

    def test_a_name_nobody_knows_stays_as_it_is(self):
        assert self._defaults("curves of today") == {
            "tube_type": "curves of today", "lamp_id": "curves of today", "name": "curves of today",
            "vs": 0.0, "vh": 0.0}

    def test_a_guessed_tube_brings_its_heater(self):
        defaults = self._defaults("test", guessed_type="EL34", guessed_vs=250.0)
        assert (defaults["tube_type"], defaults["vs"], defaults["vh"]) == ("EL34", 250.0, 6.3)

    @pytest.mark.parametrize("stem", ["ECC83_L1_scan", "ecc83", "12AX7_L1"])
    def test_the_tube_a_name_begins_with(self, stem):
        """Whatever stands behind it, and under any of its names."""
        defaults = self._defaults(stem)
        assert (defaults["tube_type"], defaults["vh"]) == ("ECC83", 12.6)
        assert defaults["lamp_id"] == defaults["name"] == stem


class TestFinalizeImport:
    def test_finalize_saves_and_adds_entry(self):
        compare_tab = MagicMock()
        tabs = MagicMock()
        ctrl = ImportController(
            parent_widget=MagicMock(),
            compare_tab=compare_tab,
            tabs=tabs,
            get_lamps=lambda: [],
        )
        dlg = MagicMock()
        dlg.tube_type = "6L6"
        dlg.lamp_id = "L1"
        dlg.name = "test"
        dlg.description = "desc"
        dlg.ug2_mode = TOPOLOGY_PENTODE

        points = [{"ua": 100, "ia": 5, "ug1": -2, "ug2": 250, "uh": 6.3}]
        saved = []

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                "app.import_controller.save_imported_measurement",
                lambda *a, **kw: saved.append((a, kw)) or "store/6L6/L1.json",
            )
            ctrl._finalize_import(dlg, points, _Format("", "", "a tracer", "tracer"),
                                  "/tmp/6L6_curves.utd", TAKEN)

        compare_tab.add_imported_entries.assert_called_once()
        entry = compare_tab.add_imported_entries.call_args[0][0][0]
        assert entry["lamp_type"] == "6L6"
        assert entry["lamp_id"] == "L1"
        assert entry["points"] == points and entry["path"] == "store/6L6/L1.json"
        assert entry["timestamp"] == entry["data"]["timestamp"] == TAKEN.timestamp
        # the file kept is what the tab shows, under the name of its source
        assert saved == [(("6L6", "L1", entry["data"]),
                          {"source": "tracer", "source_stem": "6L6_curves", "in_place_of": None})]
        kept = {key: entry["data"][key] for key in (
            "tube_type", "lamp_id", "name", "description", "points", "source", "source_file")}
        assert kept == {
            "tube_type": "6L6", "lamp_id": "L1", "name": "test", "description": "desc",
            "points": points, "source": "a tracer", "source_file": "/tmp/6L6_curves.utd"}
        tabs.setCurrentWidget.assert_called_once_with(compare_tab)


    def test_finalize_save_error_still_adds_entry(self):
        """If save_imported_measurement raises, entry should still be added to compare_tab."""
        compare_tab = MagicMock()
        tabs = MagicMock()
        parent = MagicMock()
        ctrl = ImportController(
            parent_widget=parent,
            compare_tab=compare_tab,
            tabs=tabs,
            get_lamps=lambda: [],
        )
        dlg = MagicMock()
        dlg.tube_type = "EL34"
        dlg.lamp_id = "L2"
        dlg.name = "broken"
        dlg.description = "desc"
        dlg.ug2_mode = TOPOLOGY_PENTODE

        points = [{"ua": 200, "ia": 10, "ug1": -5, "ug2": 250, "uh": 6.3}]

        def _raise(*a, **kw):
            raise OSError("disk full")

        box = MagicMock()
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("app.import_controller.save_imported_measurement", _raise)
            mp.setattr("app.import_controller.QMessageBox", box)
            ctrl._finalize_import(dlg, points, _Format("", "", "test", "test"), "/tmp/x.utd", TAKEN)

        # the user is told the file was not kept ...
        box.warning.assert_called_once()
        assert box.warning.call_args[0][2] == t(
            "msg.Import_autosave_failed", error="disk full")
        # ... and the entry is still added despite the save failure
        compare_tab.add_imported_entries.assert_called_once()
        entry = compare_tab.add_imported_entries.call_args[0][0][0]
        assert entry["lamp_type"] == "EL34" and "path" not in entry

    def test_finalize_builds_correct_topology(self):
        """Verify topology payload is included in the measurement."""
        compare_tab = MagicMock()
        ctrl = ImportController(
            parent_widget=MagicMock(),
            compare_tab=compare_tab,
            tabs=MagicMock(),
            get_lamps=lambda: [],
        )
        dlg = MagicMock()
        dlg.tube_type = "12AX7"
        dlg.lamp_id = "L1"
        dlg.name = "test"
        dlg.description = ""
        dlg.ug2_mode = TOPOLOGY_TRIODE

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("app.import_controller.save_imported_measurement", lambda *a, **kw: None)
            ctrl._finalize_import(dlg, [{"ua": 100, "ia": 1}], _Format("", "", "test", "test"), "/f", TAKEN)

        entry = compare_tab.add_imported_entries.call_args[0][0][0]
        data = entry["data"]
        assert data.get("topology") == TOPOLOGY_TRIODE


class TestTheDialogFillsWhatTheFileLacks:
    """The Ug2 and Uh of the import dialog stand in for a reading the file
    does not hold, and only there; left at 0 they put no reading in."""

    # a curve of an EL84: the screen voltage of the first point not read
    CSV = "Ua;Ug1;Ug2;Ia\n150;-8;;36.0\n200;-8;245;42.0\n"

    @staticmethod
    def _taken(monkeypatch, ug2, uh, start):
        monkeypatch.setattr(ImportMetaDialog, "exec",
                            lambda dialog: ImportMetaDialog.DialogCode.Accepted)
        monkeypatch.setattr(ImportMetaDialog, "ug2", property(lambda dialog: ug2))
        monkeypatch.setattr(ImportMetaDialog, "uh", property(lambda dialog: uh))
        controller = ImportController(None, None, None, lambda: [])
        taken = []
        monkeypatch.setattr(controller, "_finalize_import",
                            lambda dialog, points, *rest: taken.extend(points))
        start(controller)
        return taken

    def _csv(self, qapp, monkeypatch, tmp_path, ug2, uh):
        path = tmp_path / "curve.csv"
        path.write_text(self.CSV, encoding="utf-8")
        monkeypatch.setattr(QFileDialog, "getOpenFileName",
                            lambda *a, **k: (str(path), ""))
        monkeypatch.setattr(CsvImportDialog, "exec",
                            lambda dialog: CsvImportDialog.DialogCode.Accepted)
        return self._taken(monkeypatch, ug2, uh, ImportController.import_csv)

    def test_a_csv_takes_them_where_it_has_no_reading(self, qapp, monkeypatch, tmp_path):
        points = self._csv(qapp, monkeypatch, tmp_path, ug2=250.0, uh=6.3)
        assert [(p["ug2"], p["uh"]) for p in points] == [(250.0, 6.3), (245.0, 6.3)]

    def test_a_csv_left_at_zero_gets_no_reading(self, qapp, monkeypatch, tmp_path):
        points = self._csv(qapp, monkeypatch, tmp_path, ug2=0.0, uh=0.0)
        assert [("ug2" in p, "uh" in p) for p in points] == [(False, False), (True, False)]

    @pytest.mark.parametrize("ug2, uh", [(0.0, 6.3), (250.0, 0.0)],
                             ids=["a triode", "no heater given"])
    def test_curvetracedata(self, qapp, monkeypatch, tmp_path, ug2, uh):
        monkeypatch.setattr(QFileDialog, "getOpenFileName",
                            lambda *a, **k: (str(tmp_path / "EL84.dat"), ""))
        monkeypatch.setattr(import_controller, "parse_curvetracedata_dat", lambda path, stats: {
            "date_str": "2025-01-29 22:34:13",
            "points": [{"ua": 150.0, "ug1": -8.0, "ia_A": 0.036},
                       {"ua": 200.0, "ug1": -8.0, "ia_A": 0.042}]})
        points = self._taken(monkeypatch, ug2, uh, ImportController.import_curvetracedata)
        given = {key: value for key, value in (("ug2", ug2), ("uh", uh)) if value}
        assert [{key: p[key] for key in ("ug2", "uh") if key in p} for p in points] == [
            given, given]

    @pytest.mark.parametrize("ug2", [0.0, 100.0], ids=["no screen", "a screen given"])
    def test_an_etracer_file_of_a_triode(self, qapp, monkeypatch, tmp_path, ug2):
        from tests.test_etracer_import import TRIODE_CSV
        path = tmp_path / "ECC83.csv"
        path.write_text(TRIODE_CSV, encoding="utf-8")
        monkeypatch.setattr(QFileDialog, "getOpenFileName",
                            lambda *a, **k: (str(path), ""))
        points = self._taken(monkeypatch, ug2, 6.3, ImportController.import_etracer)
        assert points
        assert {p.get("ug2") for p in points} == {ug2 or None}
        assert {p.get("uh") for p in points} == {6.3}
