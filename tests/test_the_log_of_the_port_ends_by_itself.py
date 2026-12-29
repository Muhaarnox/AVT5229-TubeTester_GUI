"""The log of the port cannot be written - the disk is full, somebody holds the
file - and that is all that happens.

The error used to come out between the two copies of a command, of which the
tester takes only two alike in a row: the emergency stop left 250/250 V and the
heater on over a port that was sound.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import pytest

from app.main_window import MainWindow
from i18n_setup import t
from lm19.label_formats import warned
from lm19.protocol import PARAM_UA, PARAM_UG1
from lm19.simulator.session import SimulatorSession
from tests._at_the_window import put_on, stands
from tests._sim_rig import quick_link, wait_for


@pytest.fixture
def no_file(tmp_path: Path) -> Path:
    """A place nothing can be written to: a folder has the name."""
    where = tmp_path / "com_trace.log"
    where.mkdir()
    return where


def test_the_command_goes_out_whole(no_file: Path) -> None:
    session = SimulatorSession()
    link = quick_link(session)
    link.set_trace(True, no_file)
    link.set_param(PARAM_UG1, 1500)
    link.set_param(PARAM_UA, 200)
    assert (session.device._setpoint["Ug1"], session.device._setpoint["Ua"]) == (1500, 200)
    assert link.ask_setpoint(PARAM_UA) == 200
    assert not link.trace_enabled and link.trace_failed


def test_begun_anew_it_is_tried_again(no_file: Path, tmp_path: Path) -> None:
    link = quick_link(SimulatorSession())
    link.set_trace(True, no_file)
    link.set_param(PARAM_UA, 0)
    written = tmp_path / "another.log"
    link.set_trace(True, written)
    link.set_param(PARAM_UA, 0)
    assert not link.trace_failed and written.read_text(encoding="utf-8").count("!Ua=0;") == 2


def test_the_emergency_stop_gets_through_and_the_window_says_that_the_log_ended(
        window: MainWindow, tester: SimulatorSession, told: List[tuple], no_file: Path) -> None:
    put_on(tester, Ug1=1000, Ua=250, Ug2=250)
    window.trace_checkbox.setChecked(True)
    window.conn_mgr.apply_trace(True, no_file)
    window._on_reset_all_clicked()
    assert (stands(tester)["Ua"], stands(tester)["Ug2"], stands(tester)["Uh"]) == (0, 0, 0)
    wait_for(lambda: not window.trace_checkbox.isChecked())
    window._end_the_emergency()
    said = window.status_label.text()
    assert said.startswith(warned(t("conn.Trace_ended", error="")).rstrip()) and "com_trace" in said
    # ... until somebody begins it again
    window.trace_checkbox.setChecked(True)
    assert "com_trace" not in window.status_label.text()
