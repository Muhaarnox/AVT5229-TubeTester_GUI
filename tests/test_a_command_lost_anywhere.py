"""The tester drops a command with a byte spoiled on the way without a word -
very rarely. Whichever of a run it is, the run comes to what it would have come
to without it.

One lost at the start of a scan ended it as "the protection is active", one of
the grid in a corner of S/R/K left the corner read while the grid was still on
its way: a resistance of 34 kOhm for 46.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import pytest

from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.scan.runner import run_scan
from lm19.scan.settings import ScanRange, ScanSettings
from lm19.simulator.faults import COMM_FAULT_LOST_COMMAND, FaultInjection
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import virtual_timebase
from lm19.simulator.tube import SPECIMEN_NOMINAL
from lm19.srk import SrkSettings, fit_zone_to_limits, measure_srk
from tests._sim_rig import quick_link, warm_up

pytestmark = pytest.mark.timeout(60)

CFG = AppConfig()


def _s_r_k(link: object) -> Tuple[float, ...]:
    settings = SrkSettings(
        ua_min=240.0, ua_max=260.0, ug1_min=-7.3, ug1_max=-6.9, ug2=250.0, calibration=CalibrationData(),
        samples=CFG.srk_samples, settle_s=CFG.srk_settle_s, ug1_verify_tolerance=CFG.ug1_verify_tolerance,
        verify_retries=CFG.srk_verify_retries, ua_tolerance=CFG.srk_ua_tolerance,
        ug2_tolerance=CFG.srk_ug2_tolerance, settle_per_volt_s=CFG.srk_settle_per_volt_s,
        settle_base_s=CFG.srk_settle_base_s, uh=6.3, pa_limit_w=14.4, pg2_limit_w=2.4)
    s, r, *_ = measure_srk(link, fit_zone_to_limits(link, settings).settings)
    return s, r


def _scan(link: object) -> Tuple[float, ...]:
    points = run_scan(link, ScanSettings(
        ua=ScanRange(100, 200, 100), ug1=ScanRange(-10, -10, 1), ug2=ScanRange(250, 250, 50), uh=6.3, ih=0.0,
        calibration=CalibrationData(), pa_max_w=12.0, pig2_max_w=2.0))
    return tuple(point["ia"] for point in points)


def _with_one_lost(run: Callable[[object], Tuple[float, ...]], lost: Optional[int]) -> Tuple[Tuple[float, ...], int]:
    """What the run comes to with that one of its commands lost (None: none),
    and how many it sends."""
    session = SimulatorSession()
    session.set_noise(False)
    session.insert("EL84", SPECIMEN_NOMINAL)
    with virtual_timebase(session):
        link = quick_link(session)
        warm_up(session, 6.3)
        sent: List[str] = []
        send = link.set_param

        def counted(name: str, value: int, delay: Optional[float] = None) -> None:
            if len(sent) == lost:
                session.set_faults(FaultInjection(comm_fault=COMM_FAULT_LOST_COMMAND, comm_remaining=1))
            sent.append(name)
            send(name, value, delay)

        link.set_param = counted                        # type: ignore[method-assign]
        return run(link), len(sent)


@pytest.mark.parametrize("run, nearly", [(_s_r_k, 0.01), (_scan, 0.02)], ids=["S/R/K", "a scan"])
def test_whichever_it_is_the_result_is_the_same(
        run: Callable[[object], Tuple[float, ...]], nearly: float) -> None:
    whole, commands = _with_one_lost(run, None)
    assert commands > 10 and all(value > 0.0 for value in whole)
    other = {lost: got for lost in range(commands)
             if (got := _with_one_lost(run, lost)[0]) != pytest.approx(whole, rel=nearly)}
    assert other == {}
