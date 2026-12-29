"""A pentode scanned under a power limit much below that of its card.

Its curves are entered at the voltage of the screen and go both ways from there.
Once one has had to end below that voltage, the ones after it only go down: the
power of the anode grows as the grid opens. The forecast and the walk refuse the
same way up by themselves, but each hotter curve tried it anew, by short steps.
"""
from __future__ import annotations

import pytest

from lm19.calibration import CalibrationData
from lm19.config import find_lamp, load_lamps
from lm19.scan import ScanRange, ScanSettings, run_scan
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import virtual_timebase
from tests._sim_rig import quick_link, warm_up


@pytest.mark.timeout(120)
def test_it_takes_minutes_and_not_a_quarter_of_an_hour() -> None:
    """A KT88 at 0.6 of its power: 176 s of the tester, and 818 with the way up
    tried at every curve."""
    card = find_lamp(load_lamps(), "KT88")
    session = SimulatorSession()
    session.insert(card.tube_type)
    with virtual_timebase(session):
        link = quick_link(session)
        warm_up(session, card.uh, 0.0)
        began = session.device.time_s
        points = run_scan(link, ScanSettings(
            ua=ScanRange(0.0, 300.0, 10.0), ug1=ScanRange(-20.0, -5.0, 1.5), ug2=ScanRange(250.0, 250.0, 50.0),
            uh=card.uh, ih=0.0, calibration=CalibrationData(), is_triode=False,
            pa_max_w=0.6 * card.pa_max, pa_over_pct=0.0, pig2_max_w=card.pig2_max, pig2_over_pct=0.0,
            ig2_max_ma=30.0, ia_max_ma=180.0))
        took_s = session.device.time_s - began
    # (some of the curves did end below the screen)
    assert len(points) > 50 and max(p["ua"] for p in points if p["ug1"] > -13.0) < 250.0
    assert took_s < 400.0
