"""A range between two voltages that has no step is refused, and said; so is one
that goes down.

The scan took one point of every curve and called it "Scan complete". From the
top of its range down the anode went watched by nobody: the screen of an EL84
stood at four times its power. And the allowance of the screen power stood beside a triode, which has no screen.
"""
from __future__ import annotations

from typing import Dict, List

import pytest
from PySide6.QtWidgets import QMessageBox

from app.main_window import MainWindow
from i18n_setup import t
from lm19.calibration import CalibrationData
from lm19.scan import ScanRange, ScanSettings, run_scan
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import virtual_timebase
from tests._sim_rig import open_link

pytestmark = [pytest.mark.smoke_ui]


@pytest.fixture
def warned(monkeypatch: pytest.MonkeyPatch) -> List[str]:
    said: List[str] = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(
        lambda _parent, _title, text, *_more: said.append(text)))
    return said


@pytest.mark.parametrize("name, follows, refused", [
    ("ua", False, True), ("ug2", False, True), ("ug2", True, False)])
def test_no_run_starts_with_it(window: MainWindow, tester: SimulatorSession, warned: List[str],
                               monkeypatch: pytest.MonkeyPatch, name: str, follows: bool, refused: bool) -> None:
    started: List[object] = []
    monkeypatch.setattr(window.scan_ctrl, "start_scan", lambda *args: started.append(args))
    (window.ug2_track_radio if follows else window.ug2_sweep_radio).setChecked(True)
    for part, value in (("start", 100.0), ("stop", 250.0), ("step", 0.0)):
        getattr(window, f"{name}_{part}").setValue(value)
    window.run_btn.click()
    assert bool(started) is not refused
    assert warned == ([t("msg.Scan_without_a_step", name=t(f"common.{name.capitalize()}"),
                         start="100", stop="250")] if refused else [])


@pytest.mark.parametrize("name, start, stop, follows, refused", [
    ("ua", 300.0, 0.0, False, True), ("ua", 200.0, 50.0, True, True),
    ("ug1", -4.0, -12.0, False, True), ("ug2", 250.0, 200.0, False, True),
    ("ug2", 250.0, 200.0, True, False),         # (it follows the anode: the fields stand for nothing)
    ("ug1", -12.0, -4.0, False, False)])
def test_no_run_starts_from_the_top_down(
        window: MainWindow, tester: SimulatorSession, warned: List[str], monkeypatch: pytest.MonkeyPatch,
        name: str, start: float, stop: float, follows: bool, refused: bool) -> None:
    started: List[object] = []
    monkeypatch.setattr(window.scan_ctrl, "start_scan", lambda *args: started.append(args))
    (window.ug2_track_radio if follows else window.ug2_sweep_radio).setChecked(True)
    for part, value in (("start", start), ("stop", stop)):
        getattr(window, f"{name}_{part}").setValue(value)
    window.run_btn.click()
    assert bool(started) is not refused
    assert warned == ([t("msg.Scan_range_goes_down", name=t(f"common.{name.capitalize()}"),
                         start=f"{start:g}", stop=f"{stop:g}")] if refused else [])


@pytest.mark.parametrize("ua, offset, refused", [
    (300.0, 50.0, True), (250.0, 50.0, False), (300.0, 0.0, False), (300.0, -50.0, False)])
def test_no_run_sends_a_screen_past_its_supply(
        window: MainWindow, tester: SimulatorSession, warned: List[str], monkeypatch: pytest.MonkeyPatch,
        ua: float, offset: float, refused: bool) -> None:
    """Told 350 V it stood at its 300, and the points above 250 V of the anode
    were filed as those of a screen 50 V over it."""
    started: List[object] = []
    monkeypatch.setattr(window.scan_ctrl, "start_scan", lambda *args: started.append(args))
    window.ug2_track_radio.setChecked(True)
    window.ua_start.setValue(50.0)
    window.ua_stop.setValue(ua)
    window.ug2_offset.setValue(offset)
    window.run_btn.click()
    assert bool(started) is not refused
    assert warned == ([t("msg.Scan_screen_past_its_supply", ua="300", offset="50", ug2="350", most="300",
                         reach="250")] if refused else [])


def test_a_triode_has_no_screen_to_send_there(
        window: MainWindow, tester: SimulatorSession, warned: List[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """... whatever the fields were left at by the pentode before it."""
    started: List[object] = []
    monkeypatch.setattr(window.scan_ctrl, "start_scan", lambda *args: started.append(args))
    window.ug2_track_radio.setChecked(True)
    window.lamp_combo.setCurrentText("6N2P")
    window.ug2_offset.setValue(50.0)
    window.ua_stop.setValue(300.0)
    assert window._is_triode and window.ug2_track_radio.isChecked()
    window.run_btn.click()
    assert started and warned == []


@pytest.mark.parametrize("upside_down, goes", [
    (dict(ua=ScanRange(300.0, 0.0, 50.0)), False),
    (dict(ug1=ScanRange(-4.0, -12.0, 2.0)), False),
    (dict(ug2=ScanRange(250.0, 200.0, 50.0)), True)])
@pytest.mark.parametrize("how", [{}, {"is_triode": True}, {"ug2_track_ua": True}])
def test_nor_does_the_engine_begin_with_one(upside_down: Dict, how: Dict, goes: bool) -> None:
    """... whoever has set it: nothing is sent to the tester. (The levels of the
    screen it takes in any order: it closes the grid between them.)"""
    settings = ScanSettings(**{"ua": ScanRange(100.0, 150.0, 50.0), "ug1": ScanRange(-12.0, -12.0, 1.0),
                               "ug2": ScanRange(200.0, 200.0, 0.0), **upside_down},
                            uh=0.0, ih=0.0, calibration=CalibrationData(), **how)
    session = SimulatorSession()
    with virtual_timebase(session):
        link = open_link(session, "EL84", "one")
        sent: List[tuple] = []
        real = link.set_param
        link.set_param = lambda *args, **more: (sent.append(args), real(*args, **more))
        if goes:
            assert run_scan(link, settings)
        else:
            with pytest.raises(ValueError, match="goes down"):
                run_scan(link, settings)
    assert bool(sent) is goes


@pytest.mark.parametrize("axis, low, high", [("ua", 200.0, 260.0), ("ug1", -9.0, -7.0)])
def test_a_zone_lies_between_its_bounds_whichever_was_typed_where(
        window: MainWindow, axis: str, low: float, high: float) -> None:
    for first, second in ((low, high), (high, low)):
        getattr(window, f"zone_{axis}_min").setValue(first)
        getattr(window, f"zone_{axis}_max").setValue(second)
        zone = window._zone_dict()
        assert (zone[f"{axis}_min"], zone[f"{axis}_max"]) == (low, high)


def test_one_voltage_needs_none(window: MainWindow, tester: SimulatorSession, warned: List[str],
                                monkeypatch: pytest.MonkeyPatch) -> None:
    started: List[object] = []
    monkeypatch.setattr(window.scan_ctrl, "start_scan", lambda *args: started.append(args))
    window.ug2_sweep_radio.setChecked(True)
    for part, value in (("start", 250.0), ("stop", 250.0), ("step", 0.0)):
        getattr(window, f"ug2_{part}").setValue(value)
    window.run_btn.click()
    assert started and warned == []


def test_a_triode_has_no_allowance_of_the_screen_power(window: MainWindow) -> None:
    for tube, has_a_screen in (("ECC83", False), ("EL84", True)):
        window.lamp_combo.setCurrentText(tube)
        assert window.pig2_over_pct.isVisibleTo(window) is has_a_screen
        assert window._pg2_over_label.isVisibleTo(window) is has_a_screen
        assert window.pa_over_pct.isVisibleTo(window)
