"""Shared rig for scenarios driven against the simulated instrument.

Every such scenario needs the same three steps before it can begin:
put a tube in the socket, open the port, and bring the heater up --
a cold cathode passes no current, and a scan of one measures nothing.
Then it needs scan settings whose settle times are short but not zero,
because the instrument has to actually be at the setpoint when the
point is read.

Kept in one place so that the scenarios differ only where they mean
to: the tube, the grid, and what is done with the points afterwards.
The timebase is NOT opened here -- it patches the ``time`` module for
the whole process, so each scenario opens it around its own work and
closes it again.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import fields
from typing import TYPE_CHECKING, Callable, Dict, Iterator, List, Optional, Union
from unittest.mock import patch

from lm19.calibration import CalibrationData
from lm19.constants import SIMULATED_PORT
from lm19.protocol import LM19Serial, encode_ih, encode_uh
from lm19.scan.io import command_heater
from lm19.scan.runner import run_scan
from lm19.scan.settings import ScanRange, ScanSettings
from lm19.simulator.session import SimulatorSession
from lm19.simulator.tube import SpecimenSpec

if TYPE_CHECKING:
    from app.main_window import MainWindow

# Indirectly heated receiving tubes in this catalogue share these.
DEFAULT_UH = 6.3
DEFAULT_IH = 0.76

# Short, but long enough for the instrument to arrive: the sweepers
# read the point as soon as the settle is over, so a zero settle
# measures the previous setpoint.
DEFAULT_SETTLE_S = 0.1

# How far from the bias it is told the grid of a tester stands, and is read,
# with nothing wrong: it comes to rest a little more negative.
GRID_OFF_V = 0.1

# Long enough for a heater switched on to be up and for its cathode to have
# followed it, seconds of the instrument.
WARMED_UP_S = 90.0

# A sweep with no screen: the field is still required.
NO_UG2 = ScanRange(start=0.0, stop=0.0, step=1.0)

# The series the plot and the analysis call "this scan". The scan
# runner does not stamp it -- the application does, on the way to the
# plot -- so scenarios that go on to render or analyse need it too.
CURRENT_SCAN_SID = 0


def open_link(
    session: SimulatorSession,
    tube_type: str,
    specimen: Union[str, SpecimenSpec],
    *,
    uh: float = DEFAULT_UH,
    ih: float = DEFAULT_IH,
) -> LM19Serial:
    """Socket a tube, open the port, and bring the tube up hot.

    ``specimen`` is a specification, or a bare identity for a tube that
    differs from its siblings in nothing but its name.
    """
    session.insert(tube_type, specimen)
    link = LM19Serial(SIMULATED_PORT)
    link.ser = session.open_port()
    command_heater(link, uh, ih)
    session.device.advance(WARMED_UP_S)
    return link


def warm_up(session: SimulatorSession, uh: float = DEFAULT_UH, ih: float = 0.0) -> None:
    """The tube in the socket hot, as a warm-up leaves it to a run: heated by
    its voltage, or with 0 V by its current."""
    device = session.device
    assert device is not None, "the port has not been opened yet"
    device.set_raw("Uh", encode_uh(uh))
    device.set_raw("Ih", encode_ih(ih))
    device.advance(WARMED_UP_S)


def quick_link(session: SimulatorSession) -> LM19Serial:
    """A link to a tester whose clock the port drives (``virtual_clock``).
    The pause the program makes between the two copies of a command is real
    time that clock does not see: none is taken."""
    link = LM19Serial(SIMULATED_PORT, set_param_delay_s=0.0)
    link.ser = session.open_port()
    return link


def scan_settings(
    *,
    ua: ScanRange,
    ug1: ScanRange,
    ug2: Optional[ScanRange] = None,
    is_triode: bool,
    settle_s: float = DEFAULT_SETTLE_S,
    uh: float = DEFAULT_UH,
    ih: float = DEFAULT_IH,
    **extra,
) -> ScanSettings:
    """Scan settings with uniform short settles, everything else default."""
    return ScanSettings(
        ua=ua, ug1=ug1, ug2=ug2 if ug2 is not None else NO_UG2,
        uh=uh, ih=ih, calibration=CalibrationData(), is_triode=is_triode,
        ua_settle_per_volt_s=0.0, ua_settle_base_s=settle_s,
        ug1_settle_per_volt_s=0.0, ug1_settle_base_s=settle_s,
        ug2_settle_per_volt_s=0.0, ug2_settle_base_s=settle_s,
        ia_samples=1, **extra,
    )


def run_and_stamp(link: LM19Serial, settings: ScanSettings) -> List[Dict]:
    """Run a scan and stamp the series the application stamps."""
    points = run_scan(link, settings)
    for point in points:
        point.setdefault("series_id", CURRENT_SCAN_SID)
    return points


# ── a window on the simulated tester, in real time ───────────────────

# How much faster than the instrument on the bench its supplies move there,
# and as much shorter every wait of the program for one of them.
SUPPLIES_FASTER = 0.05


@contextmanager
def window_on_a_tester(window: "MainWindow", tube: str = "EL84", *,
                       heated: bool = True) -> Iterator[SimulatorSession]:
    """The window connected to a simulated tester of its own, its threads
    and its port real; a warm tube of that type in the socket, and chosen."""
    session = SimulatorSession()
    session.configure(settle_scale=SUPPLIES_FASTER)
    session.insert(tube, "T")
    settings = window.app_config
    for field in fields(settings):
        if "_settle_" in field.name or field.name == "serial_set_param_delay_s":
            setattr(settings, field.name, getattr(settings, field.name) * SUPPLIES_FASTER)
    window.lamp_combo.setCurrentText(tube)
    window.srk_measure_separately.setChecked(False)
    window.preheat_enabled.setChecked(False)
    if heated:
        # warm before anybody looks: a heater seen off counts its warm-up
        # from the moment it is seen on
        session.open_port().close()
        warm_up(session)
    with patch("lm19.simulator.session.session", session):
        window.conn_mgr.connect_port(SIMULATED_PORT)
        # (warm for long, or its heater is seen off in a moment)
        window.warm_up.has_stood(*window._heater_fields(), 3600.0)
        yield session


def time_passes(seconds: float, holds: Callable[[], bool] = lambda: True) -> None:
    """The life of the window goes on for so long, and *holds* does all the
    while. (Waited for, what is true already lets nothing come.)"""
    from PySide6.QtWidgets import QApplication

    ends = time.perf_counter() + seconds
    while time.perf_counter() < ends:
        QApplication.processEvents()
        assert holds(), f"it held no longer, {ends - time.perf_counter():.2f} s before the end"
        time.sleep(0.002)


def wait_for(condition: Callable[[], bool], seconds: float = 5.0) -> None:
    """The life of the window goes on until *condition* holds."""
    from PySide6.QtWidgets import QApplication

    ends = time.perf_counter() + seconds
    while not condition():
        assert time.perf_counter() < ends, "it did not come to that"
        QApplication.processEvents()
        time.sleep(0.002)
