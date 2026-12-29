"""The live values stand beside the limits and the heater of the tube they are of.

While a run goes on another tube is chosen, to arm the next one or to look at its
card. The heater of the EL84 that was scanned read "50 %" then, the half of what an
ECC83 is heated by, and its anode was over the limit of that tube.
"""
from __future__ import annotations

from typing import Callable, Dict, List

import pytest

from app.live_panel import LivePanel
from app.main_window import MainWindow
from i18n_setup import t
from lm19.config import LampConfig, find_lamp
from lm19.protocol import encode_ih, encode_uh
from lm19.simulator.session import SimulatorSession
from tests._at_the_window import start_a_scan
from tests._sim_rig import wait_for


pytestmark = [pytest.mark.smoke_ui, pytest.mark.timeout(60)]

THE_ONE_MEASURED, THE_NEXT = "EL84", "ECC83"


def _a_health_test(window: MainWindow) -> None:
    window.health_tab.tube_combo.setCurrentText(THE_ONE_MEASURED)
    window.health_tab.lamp_id_edit.setText("T")
    window.health_tab._start_test()


def _a_preheat_for_a_health_test(window: MainWindow) -> None:
    window.preheat_enabled.setChecked(True)
    window._start_preheat_of(find_lamp(window.lamps, THE_ONE_MEASURED))


RUNS: Dict[str, Callable[[MainWindow], None]] = {
    "a scan": start_a_scan,
    "an S/R/K": lambda window: window._measure_srk(),
    "a Health test": _a_health_test,
    "a preheat for one": _a_preheat_for_a_health_test,
}


def _the_poll_reads(window: MainWindow) -> None:
    """A reading of the poll: of an EL84 at rest."""
    window._update_live_params({
        "ua": 0, "ug1": 2400, "ug2": 0, "uh": encode_uh(6.3), "ih": encode_ih(0.76), "ia": 0, "ig2": 0,
        "ia_range": 0, "an": 1, "er": 0})


def _panels(window: MainWindow) -> List[LivePanel]:
    return [window.live_panel, window.manual_tab.live_panel, window.health_tab.live_panel]


def _is_of(panel: LivePanel, lamp: LampConfig) -> bool:
    return (panel._nominal_uh, panel._pa_max, panel._pg2_max) == (
        lamp.uh, lamp.pa_max, lamp.pig2_max or 0.0)


@pytest.mark.parametrize("what", sorted(RUNS))
def test_another_tube_chosen_meanwhile_is_not_theirs(
        window: MainWindow, tester: SimulatorSession, told: List[tuple],
        monkeypatch: pytest.MonkeyPatch, what: str) -> None:
    monkeypatch.setattr("PySide6.QtWidgets.QMessageBox.question", staticmethod(
        lambda *_args: pytest.fail("nothing is asked of a warm EL84")))
    measured, following = (find_lamp(window.lamps, tube) for tube in (THE_ONE_MEASURED, THE_NEXT))
    assert measured.uh != following.uh and measured.pa_max != following.pa_max
    RUNS[what](window)
    wait_for(lambda: window._hw_busy_reason() is not None, 5.0)
    window.lamp_combo.setCurrentText(THE_NEXT)
    window.health_tab.tube_combo.setCurrentText(THE_NEXT)
    assert window._hw_busy_reason() is not None, "the run ended before the tube was chosen"
    _the_poll_reads(window)
    for panel in _panels(window):
        assert _is_of(panel, measured), panel.title()
    window._on_reset_all_clicked()
    wait_for(lambda: window._hw_busy_reason() is None, 20.0)
    _the_poll_reads(window)
    for panel in _panels(window):
        assert _is_of(panel, following), panel.title()


def test_a_tube_chosen_with_nothing_running_is_theirs_at_once(window: MainWindow) -> None:
    """With the port closed no poll comes, and the last readings are looked at still."""
    for tube in (THE_NEXT, THE_ONE_MEASURED):
        window.lamp_combo.setCurrentText(tube)
        window.health_tab.tube_combo.setCurrentText(tube)
        for panel in _panels(window):
            assert _is_of(panel, find_lamp(window.lamps, tube)), (tube, panel.title())


def test_each_point_of_a_scan_stands_beside_its_own(
        window: MainWindow, tester: SimulatorSession, told: List[tuple]) -> None:
    """The poll waits while a scan goes on: what it was last told of another
    tube - a preheat for the Health tab was over a moment before - stood there
    through the whole of it."""
    start_a_scan(window)
    window.conn_mgr.live_params.disconnect()    # (a poll answered late judges them as well)
    other = find_lamp(window.lamps, THE_NEXT)
    window.live_panel.set_nominal_heater(other.uh, other.ih)
    taken = len(window.plot_mgr.scan_points())
    wait_for(lambda: len(window.plot_mgr.scan_points()) > taken + 1, 8.0)
    assert _is_of(window.live_panel, find_lamp(window.lamps, THE_ONE_MEASURED))
    window._on_reset_all_clicked()
    wait_for(lambda: window._hw_busy_reason() is None, 20.0)


def test_the_heater_of_the_tube_scanned_is_right(
        window: MainWindow, tester: SimulatorSession, told: List[tuple]) -> None:
    """What stood on the screen: a mark beside a heater that was right."""
    start_a_scan(window)
    window.lamp_combo.setCurrentText(THE_NEXT)
    taken = len(window.plot_mgr.scan_points())
    wait_for(lambda: len(window.plot_mgr.scan_points()) > taken + 2, 8.0)
    assert t("live.Heater_off_badge", pct=50) not in window.live_panel.lbl_uh.text()
    limit = find_lamp(window.lamps, THE_ONE_MEASURED).pa_max * (1 + window.pa_over_pct.value() / 100)
    assert f"{limit:.1f}" in window.live_panel.lbl_pa.text()
    window._on_reset_all_clicked()
    wait_for(lambda: window._hw_busy_reason() is None, 20.0)
