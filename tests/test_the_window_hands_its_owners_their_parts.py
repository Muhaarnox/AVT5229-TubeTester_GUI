"""The window hands every owner of a part of its work what that works with.

A part left out does not start; one put in the place of another does, and works
on the wrong thing without a word: the lamp of the next run in the place of the
one measured, the pictures of the report in the other's order.
"""
from __future__ import annotations

import inspect
from typing import Any, Callable, Dict, Tuple

import pytest

from app.amp_report_export import ReportOfTheStage
from app.main_window import MainWindow
from app.optimize_controller import OptimizerOfTheStage
from app.plot_records import RecordsOfThePlots
from app.plots_export import ExportOfThePlots
from app.run_labels import LabelsOfTheRun
from app.saved_by_hand import SavedByHand
from app.scan_settings_file import ScanSettingsFile
from app.stage_card import CardOfTheStage
from app.stage_of_the_panel import StageOfThePanel
from app.stage_verifier import StageVerifier
from lm19.constants import TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED

pytestmark = [pytest.mark.smoke_ui]

TUBE, LAMP_ID, NAME = "EL84", "L7", "the third evening"

Part = Callable[[MainWindow], Any]


class _Asked:
    """A part that is asked anew each time: what it answers."""

    def __init__(self, answer: Part, *of: object) -> None:
        self.answer, self.of = answer, of


def _same(window: MainWindow) -> Dict[str, Any]:
    """The parts that several of the owners are handed."""
    return {
        "window": window, "stage": window.amplifier.stage, "plots": window.plot_mgr, "config": window.app_config,
        "panel": window.amp_control_panel, "tab": window.amplifier_tab, "engine": window.amp_engine,
        "srk": window.srk, "records": window.records, "optimizer": window.amplifier.optimizer,
        "verifier": window.amplifier.verifier, "line": window.working_line, "manual": window.manual_tab,
        "screen_levels": window.ug2_calc_combo, "filled": window._filled_by_the_card,
        "lamps": _Asked(lambda w: w.lamps), "chosen_tube": _Asked(lambda _w: TUBE),
        "last_analysis": _Asked(lambda w: w.amplifier.result),
        "scan_in_progress": _Asked(lambda _w: True),
    }


def _the_fields_of_the_mode(window: MainWindow) -> None:
    """(of what does something, not what it answers: the offset is for a screen
    that follows the anode, as the one of this window does)"""
    assert window.ug2_offset.isEnabled() and not window.ug2_start.isEnabled()


# The owners, where the window keeps them, and the parts of each that are its own.
OWNERS: Tuple[Tuple[type, Part, Dict[str, Any]], ...] = (
    (StageOfThePanel, lambda w: w.amplifier.stage, {}),
    (CardOfTheStage, lambda w: w.amplifier.card, {"warn": lambda w: w.warning_indicator.tell}),
    (OptimizerOfTheStage, lambda w: w.amplifier.optimizer, {
        "analysis_now": lambda w: w.amplifier.analysis_now, "warn": lambda w: w.warning_indicator.tell}),
    (StageVerifier, lambda w: w.amplifier.verifier, {}),
    (ReportOfTheStage, lambda w: w.amplifier.report, {}),
    (RecordsOfThePlots, lambda w: w.records, {
        "labels_of_the_run": lambda w: w.run_labels.of_the_run, "labels_of_the_next": lambda w: w._scan_meta_live_fields}),
    (ExportOfThePlots, lambda w: w.exports, {
        "pictures": lambda w: (w.plot, w.transfer_plot),
        "mode_of_the_next_run": _Asked(lambda _w: TOPOLOGY_TRIODE_CONNECTED),
        "name_of_the_run": _Asked(lambda _w: NAME)}),
    (SavedByHand, lambda w: w.by_hand, {
        "lamp_on_the_panel": _Asked(lambda _w: (TUBE, LAMP_ID)), "labels_of": lambda w: w.run_labels.of_tube,
        "save": lambda w: w._save_and_display_measurement, "may_be_filed": lambda w: w._may_be_filed}),
    (LabelsOfTheRun, lambda w: w.run_labels, {
        "live": lambda w: w._scan_meta_live_fields, "record_now": lambda w: w._build_scan_metadata,
        "scan_runs": _Asked(lambda _w: True)}),
    (ScanSettingsFile, lambda w: w.settings_file, {
        "controls": lambda w: w._controls_of_the_settings(), "chosen_level": lambda w: w.plot_mgr.chosen_ug2_level,
        "screen_mode_is_set": _Asked(_the_fields_of_the_mode)}),
)


@pytest.fixture
def told_apart(window: MainWindow) -> MainWindow:
    """A window whose parts all answer differently."""
    window.lamp_combo.setCurrentIndex(window.lamp_combo.findText(TUBE))
    window.lamp_panel.lamp_id_edit.setText(LAMP_ID)
    window.measurement_name_edit.setText(NAME)
    window.ug2_track_radio.setChecked(True)
    window.amplifier.result = object()
    window.scan_in_progress = True
    yield window
    window.scan_in_progress = False
    window.amplifier.result = None


@pytest.mark.parametrize("kind, kept, own", OWNERS, ids=[kind.__name__ for kind, _kept, _own in OWNERS])
def test_each_works_with_its_own(told_apart: MainWindow, kind: type, kept: Part, own: Dict[str, Any]) -> None:
    window = told_apart
    owner, shared = kept(window), _same(window)
    assert type(owner) is kind
    names = [name for name in inspect.signature(kind.__init__).parameters if name != "self"]
    assert set(own) <= set(names)
    for name in names:
        held = getattr(owner, f"_{name}") if hasattr(owner, f"_{name}") else getattr(owner, name)
        wanted = own.get(name, shared.get(name))
        assert wanted is not None, f"{kind.__name__} has a part {name!r} nobody checks"
        if isinstance(wanted, _Asked):
            assert held() == wanted.answer(window), name
        elif name in own:
            assert held == own[name](window), name
        else:
            assert held is wanted, name


def test_the_mode_of_the_next_run_is_asked_when_it_is_needed(told_apart: MainWindow) -> None:
    window = told_apart
    window._is_triode = True
    assert window.exports._mode_of_the_next_run() == TOPOLOGY_TRIODE
