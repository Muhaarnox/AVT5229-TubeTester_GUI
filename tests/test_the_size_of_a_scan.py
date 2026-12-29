"""How many points a scan has and how long they take is seen before it is begun.

The fields an EL84 is chosen with came to 1331 points: half an hour under them
was a surprise.
"""
from __future__ import annotations

import re
from dataclasses import replace
from typing import Dict, Optional
from unittest.mock import MagicMock

import pytest

from app.main_window import MainWindow
from i18n_setup import t
from lm19.calibration import CalibrationData
from lm19.config import find_lamp
from lm19.constants import TOPOLOGY_TRIODE
from lm19.scan import ScanRange, ScanSettings, run_scan, scan_point_count, scan_takes_s
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import virtual_timebase
from tests._sim_rig import open_link


def _said(window: MainWindow) -> str:
    return window.scan_progress_bar.format()


def _size(points: int, minutes: int) -> str:
    return t("action.Scan_size", points=points, minutes=minutes)


@pytest.fixture
def chosen(window: MainWindow) -> MainWindow:
    window.lamp_combo.setCurrentText("EL84")
    return window


class TestBeforeItIsBegun:

    def test_it_is_told_with_the_tube(self, chosen: MainWindow) -> None:
        settings = chosen._scan_settings()
        points = scan_point_count(settings)
        assert points == 11 ** 3
        assert _said(chosen) == _size(points, round(scan_takes_s(settings) / 60.0))
        assert chosen.scan_progress_bar.value() == 0

    @pytest.mark.parametrize("field, value, points", [
        ("ua_step", 20.0, 6 * 11 * 11), ("ug1_step", 2.0, 11 * 6 * 11), ("ug2_stop", 250.0, 11 * 11 * 6),
        ("ua_start", 250.0, 6 * 11 * 11)])
    def test_it_goes_with_every_field(self, chosen: MainWindow, field: str, value: float, points: int) -> None:
        getattr(chosen, field).setValue(value)
        assert int(re.search(r"\d+", _said(chosen)).group()) == points

    def test_a_screen_on_the_anode_has_no_levels_of_its_own(self, chosen: MainWindow) -> None:
        chosen.ug2_track_radio.setChecked(True)
        assert int(re.search(r"\d+", _said(chosen)).group()) == 11 * 11

    def test_nor_a_triode_whatever_the_fields_hold(self, chosen: MainWindow) -> None:
        chosen.lamp_combo.setCurrentText("6S19P")
        settings = chosen._scan_settings()
        assert settings.is_triode and scan_point_count(settings) == 11 * 11
        assert int(re.search(r"\d+", _said(chosen)).group()) == 11 * 11

    def test_one_chosen_over_fields_that_need_no_change(self, chosen: MainWindow) -> None:
        """The fields tell of themselves when they change; the tube does not."""
        fields = [f"{axis}_{end}" for axis in ("ua", "ug1") for end in ("start", "stop", "step")]
        chosen.lamp_combo.setCurrentText("6S19P")
        of_the_triode = {name: getattr(chosen, name).value() for name in fields}
        chosen.lamp_combo.setCurrentText("EL84")
        for name, value in of_the_triode.items():
            getattr(chosen, name).setValue(value)
        assert int(re.search(r"\d+", _said(chosen)).group()) == 11 ** 3
        chosen.lamp_combo.setCurrentText("6S19P")
        assert int(re.search(r"\d+", _said(chosen)).group()) == 11 * 11

    def test_a_triode_whose_card_holds_the_fields_of_a_pentode(self, chosen: MainWindow) -> None:
        """No field changes, and none of them tells: a card made from that of
        an EL84 by its topology alone."""
        card = replace(find_lamp(chosen.lamps, "EL84"), tube_type="TRIODE", topology=TOPOLOGY_TRIODE)
        chosen.lamps.append(card)
        chosen.lamp_combo.addItem(card.tube_type)
        assert int(re.search(r"\d+", _said(chosen)).group()) == 11 ** 3
        chosen.lamp_combo.setCurrentText(card.tube_type)
        assert int(re.search(r"\d+", _said(chosen)).group()) == 11 * 11

    def test_the_samples_make_it_longer_and_a_refinement_larger(self, chosen: MainWindow) -> None:
        before = _said(chosen)
        chosen.ia_samples_spin.setValue(10)
        assert _said(chosen) != before
        points, minutes = scan_point_count(chosen._scan_settings()), round(scan_takes_s(chosen._scan_settings()) / 60.0)
        chosen.refine_cb.setChecked(not chosen.refine_cb.isChecked())
        assert _said(chosen) == t("action.Scan_size_refined", points=points, minutes=minutes)

    def test_it_is_the_scan_that_is_begun(self, chosen: MainWindow) -> None:
        client = MagicMock()
        client.is_open.return_value = True
        chosen.conn_mgr._client = client
        chosen.scan_ctrl.start_scan = MagicMock()
        told = _said(chosen)
        chosen._run_scan()
        begun = chosen.scan_ctrl.start_scan.call_args.args[1]
        assert told == _size(scan_point_count(begun), round(scan_takes_s(begun) / 60.0))

    def test_one_that_goes_on_shows_how_far_it_is(self, chosen: MainWindow) -> None:
        chosen.scan_in_progress = True
        chosen.scan_progress_bar.setFormat("%p% - 1:20")
        chosen.ua_step.setValue(20.0)
        assert _said(chosen) == "%p% - 1:20"


@pytest.mark.parametrize("tube, ua, ug1, ug2, how", [
    ("ECC83", ScanRange(100.0, 250.0, 25.0), ScanRange(-3.0, -1.0, 1.0), None, {"is_triode": True}),
    ("EL84", ScanRange(50.0, 200.0, 25.0), ScanRange(-12.0, -8.0, 2.0), None, {"is_triode": False, "ug2_track_ua": True}),
    ("EL84", ScanRange(50.0, 250.0, 50.0), ScanRange(-12.0, -8.0, 2.0), ScanRange(200.0, 200.0, 0.0), {"is_triode": False})],
    ids=["a triode", "a screen on the anode", "a screen of its own"])
def test_it_takes_about_as_long_as_it_says(tube: str, ua: ScanRange, ug1: ScanRange, ug2: Optional[ScanRange],
                                           how: Dict) -> None:
    """From half of it to a fifth more. The simulated tester goes at the pace
    of the real one: with the waits the program has by itself, and the pause
    between the copies of a command."""
    settings = ScanSettings(ua=ua, ug1=ug1, ug2=ug2 or ScanRange(0.0, 0.0, 0.0), uh=0.0, ih=0.0,
                            calibration=CalibrationData(), **how)
    session = SimulatorSession()
    events = []
    with virtual_timebase(session):
        link = open_link(session, tube, "one")
        points = run_scan(link, settings, progress=events.append)
    assert len(points) == scan_point_count(settings)        # (no limit cuts it)
    assert 0.5 * scan_takes_s(settings) <= events[-1]["duration_s"] <= 1.2 * scan_takes_s(settings)


def test_a_screen_that_goes_along_with_the_anode_takes_its_time() -> None:
    """Every step of the anode is one of the screen too."""
    own = ScanSettings(ua=ScanRange(50.0, 250.0, 25.0), ug1=ScanRange(-12.0, -8.0, 2.0), ug2=ScanRange(200.0, 200.0, 0.0),
                       uh=0.0, ih=0.0, calibration=CalibrationData(), is_triode=False)
    tied = replace(own, ug2_track_ua=True)
    assert scan_point_count(tied) == scan_point_count(own)
    assert scan_takes_s(tied) > 1.1 * scan_takes_s(own)
