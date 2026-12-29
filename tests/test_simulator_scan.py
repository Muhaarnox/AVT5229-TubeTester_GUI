"""A scan at two levels of the screen against the virtual tester.

It drives the real ``run_scan`` through the real serial class over the
simulated instrument and checks the curve families it brings back. (The
limits of a scan, in each of its three modes, are pinned on the same
instrument in ``test_scan_stops_before_the_limit.py``.)
"""
from __future__ import annotations

import pytest

from lm19.calibration import CalibrationData
from lm19.scan.runner import run_scan
from lm19.scan.settings import ScanRange, ScanSettings
from lm19.simulator.session import SimulatorSession
from lm19.simulator.tube import SPECIMEN_NOMINAL
from lm19.simulator.timebase import FAST_SETTLE_SCALE
from tests._sim_rig import quick_link, warm_up

PENTODE = "EL84"

# Settle times are shrunk to keep a scenario in milliseconds; the instrument
# still has to arrive, which the simulator's fast profile guarantees.
_FAST_SETTLE = dict(
    ua_settle_per_volt_s=0.0, ua_settle_base_s=0.0,
    ug1_settle_per_volt_s=0.0, ug1_settle_base_s=0.0,
    ug2_settle_per_volt_s=0.0, ug2_settle_base_s=0.0,
    ia_samples=1,
)


def _identity_calibration() -> CalibrationData:
    """Default coefficients: gain 1, offset 0 on every channel.

    The application always hands the runner a calibration object, so a
    scenario that left it out would not be exercising the real path.
    """
    return CalibrationData()


@pytest.fixture
def tester():
    """A simulated instrument and the application's own link to it."""
    own = SimulatorSession()
    own.configure(virtual_clock=True, settle_scale=FAST_SETTLE_SCALE)

    def connect(tube_type, specimen=SPECIMEN_NOMINAL):
        own.insert(tube_type, specimen)
        link = quick_link(own)        # the port this session owns
        warm_up(own)
        return link

    yield connect


class TestIndependentScreenScan:
    def test_two_screen_levels_give_two_families(self, tester):
        link = tester(PENTODE)
        settings = ScanSettings(
            ua=ScanRange(start=120.0, stop=220.0, step=50.0),
            ug1=ScanRange(start=-12.0, stop=-8.0, step=4.0),
            ug2=ScanRange(start=180.0, stop=250.0, step=70.0),
            uh=6.3, ih=0.76, calibration=_identity_calibration(), is_triode=False, **_FAST_SETTLE,
        )
        points = run_scan(link, settings)

        assert points, "no points collected"
        levels = sorted({round(p["ug2"] / 10.0) * 10 for p in points})
        assert len(levels) == 2, f"expected two screen levels, got {levels}"
        for p in points:
            assert p["ia"] > 0.0
            # A pentode draws screen current; a reading of exactly zero would
            # mean the screen channel never reached the tube.
            assert p["ig2"] > 0.0, p

        # A higher screen voltage passes more anode current at the same bias.
        by_level = {}
        for p in points:
            key = round(p["ug2"] / 10.0) * 10
            by_level.setdefault(key, []).append(p["ia"])
        low, high = levels
        assert max(by_level[high]) > max(by_level[low])
