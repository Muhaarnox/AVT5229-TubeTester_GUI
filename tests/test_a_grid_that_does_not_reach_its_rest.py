"""A grid output that gives a little less than it is told, and a calibration
that knows it: told -24 V, the grid stands at -23.5 V, and no correction
brings it lower - the command ends at its limit.

A scan and S/R/K start from a locked grid. Waited for at -24 V, the lock was a
setpoint that failed: S/R/K was refused, and a scan counted its outputs as
off.
"""
from __future__ import annotations

from typing import Dict, Iterator, List, Optional

import pytest

from lm19.calibration import CAL_READ, CAL_SET, SET_LIMITS, CalibrationData, bias_it_comes_to, rest_bias
from lm19.app_config import AppConfig
from lm19.config import find_lamp, load_lamps
from lm19.health import run_health_test
from lm19.health_refs import REFERENCE_SOURCE_DATASHEET, _datasheet_reference
from lm19.protocol import encode_ug1, encode_uh
from lm19.scan import ScanRange, ScanSettings, run_scan
from lm19.scan.events import COUNT_OFF_SETPOINT, SCAN_EVENT_SUMMARY
from lm19.scan.protection import with_the_heater_it_finds
from lm19.srk import SrkSettings, fit_zone_to_limits, measure_srk
from lm19.simulator.device import ReadError
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import virtual_timebase
from lm19.simulator.tube import SpecimenSpec
from tests._health_rig import a_run
from tests._sim_rig import GRID_OFF_V, quick_link

UH_V = 6.3
PA_MAX_W = 12.0
WIRE_LIMIT = encode_ug1(SET_LIMITS["ug1"][0])


def _calibrated(share: float) -> CalibrationData:
    """... of a grid that gives *share* of what it is told: the tester
    regulates it by what it reads of it, and reads as much too much."""
    calibration = CalibrationData()
    calibration.set_channel("ug1", CAL_SET, 1.0 / share, 0.0)
    calibration.set_channel("ug1", CAL_READ, share, 0.0)
    return calibration


class TestWhereItRests:

    @pytest.mark.parametrize("share, rests", [
        (1.0, -24.0), (0.98, -23.52), (0.995, -23.88),
        (1.05, -24.0)])                   # one that gives more is told less
    def test_it_is_where_the_output_goes(self, share: float, rests: float) -> None:
        assert rest_bias(_calibrated(share)) == pytest.approx(rests, abs=0.041)

    @pytest.mark.parametrize("share", [1.0, 0.924, 0.936, 0.98, 0.983, 0.995, 1.05])
    def test_it_can_be_told(self, share: float, caplog: pytest.LogCaptureFixture) -> None:
        """Inside the limit of the command, and not deeper than it goes."""
        calibration = _calibrated(share)
        rest = rest_bias(calibration)
        assert -24.0 <= calibration.apply_set("ug1", rest)
        assert not caplog.records               # "clamped"
        assert rest * 1.0 >= -24.0 * min(share, 1.0) - 1e-9

    def test_an_instrument_that_is_not_calibrated(self) -> None:
        assert rest_bias(None) == rest_bias(CalibrationData()) == SET_LIMITS["ug1"][0]


class TestWhereItComesTo:

    @pytest.mark.parametrize("calibration", [None, CalibrationData()])
    def test_to_what_it_is_asked_for(self, calibration: Optional[CalibrationData]) -> None:
        assert [bias_it_comes_to(calibration, ug1) for ug1 in (0.0, -0.05, -7.3)] == [0.0, -0.05, -7.3]

    def test_but_not_past_its_ends(self) -> None:
        """One that gives a little more than it is told stands at -0.15 V when
        told nought."""
        shifted = CalibrationData()
        shifted.set_channel("ug1", CAL_SET, 1.0, 0.15)
        assert [bias_it_comes_to(shifted, ug1) for ug1 in (0.0, -0.05, -7.3)] == pytest.approx([-0.15, -0.15, -7.3])
        assert bias_it_comes_to(_calibrated(0.98), -24.0) == rest_bias(_calibrated(0.98))

    @pytest.mark.parametrize("run", ["S/R/K", "Health"])
    def test_a_tube_of_no_bias_is_measured_on_such_a_tester(self, run: str) -> None:
        """"Ug1 does not stand where it was told: target=0.00, actual=-0.23"."""
        shifted = CalibrationData()
        shifted.set_channel("ug1", CAL_SET, 1.0, 0.15)
        shifted.set_channel("ug1", CAL_READ, 1.0, -0.15)
        lamp = find_lamp(load_lamps(), "ECL82T")
        session = SimulatorSession()
        session.set_read_error(ReadError(offset={"ug1": -0.15}))
        session.insert("ECL82T", SpecimenSpec("the tube"))
        with virtual_timebase(session):
            link = quick_link(session)
            link.set_param("An", lamp.measuring_anode)
            link.set_param("Uh", encode_uh(lamp.uh))
            session.device.advance(120.0)
            if run == "S/R/K":
                settings = with_the_heater_it_finds(link, SrkSettings(
                    ua_min=lamp.ua - 10.0, ua_max=lamp.ua + 10.0, ug1_min=-0.4, ug1_max=0.0, ug2=0.0, is_triode=True,
                    calibration=shifted, an=lamp.measuring_anode, pa_limit_w=1.2 * lamp.pa_max))
                s, *_rest = measure_srk(link, fit_zone_to_limits(link, settings).settings)
            else:
                record = run_health_test(link, lamp, AppConfig(), shifted, "L1", "", REFERENCE_SOURCE_DATASHEET,
                                         _datasheet_reference(lamp, "Datasheet", None, None), emission_enabled=False)
                s = record["srk"]["s"]
        assert s == pytest.approx(lamp.s, rel=0.25)


class _WeakGrid:
    """A link to a simulated tester whose grid gives *share* of what it is told."""

    def __init__(self, share: float) -> None:
        self.session = SimulatorSession()
        self.session.set_noise(False)
        self.session.set_read_error(ReadError(gain={"ug1": share}))
        self.session.insert("EL84", SpecimenSpec("the tube"))
        self.calibration = _calibrated(share)
        self.told: List[int] = []

    def open(self) -> None:
        self.link = quick_link(self.session)
        tell = self.link.set_param

        def told(name: str, value: int, delay: float = 0.0) -> None:
            if name == "Ug1":
                self.told.append(value)
            tell(name, value, delay)

        self.link.set_param = told
        tell("Uh", round(UH_V * 10))
        self.session.device.advance(60.0)


@pytest.fixture(params=[1.0, 0.98], ids=["a true grid", "a weak grid"])
def tester(request: pytest.FixtureRequest) -> Iterator[_WeakGrid]:
    made = _WeakGrid(request.param)
    with virtual_timebase(made.session):
        made.open()
        yield made


def test_s_r_k_are_measured(tester: _WeakGrid) -> None:
    settings = SrkSettings(
        ua_min=220.0, ua_max=250.0, ug1_min=-9.0, ug1_max=-7.0, ug2=230.0, samples=1,
        calibration=tester.calibration, uh=UH_V, pa_limit_w=PA_MAX_W, ug1_verify_tolerance=0.1)
    fit = fit_zone_to_limits(tester.link, settings)
    s, _r, _k, points, _uncertainty = measure_srk(tester.link, fit.settings)
    assert s == pytest.approx(8.5, rel=0.1) and len(points) == 4
    assert max(tester.told) <= WIRE_LIMIT


@pytest.mark.parametrize("mode", [{}, {"ug2_track_ua": True}], ids=["its own screen", "the screen tied"])
def test_every_output_of_a_scan_comes_where_it_is_sent(tester: _WeakGrid, mode: Dict[str, bool]) -> None:
    told: List[Dict] = []
    points = run_scan(tester.link, ScanSettings(
        ua=ScanRange(150.0, 200.0, 50.0), ug1=ScanRange(-10.0, -8.0, 2.0), ug2=ScanRange(200.0, 250.0, 50.0),
        uh=UH_V, ih=0.0, calibration=tester.calibration, ia_samples=1, pa_max_w=PA_MAX_W,
        pig2_max_w=2.0, **mode), progress=told.append)
    summary = [event for event in told if event.get("event") == SCAN_EVENT_SUMMARY][-1]
    assert points and summary[COUNT_OFF_SETPOINT] == 0
    # the curves are walked into from the lock: it was told
    assert min(tester.told) < WIRE_LIMIT <= max(tester.told) + 4
    assert max(tester.told) <= WIRE_LIMIT


class TestAGridThatGoesNoFurtherIsNotLetGo:
    """Nine tenths of what it is told: -21.6 V at the lock, 2.4 V short of the
    command. That is as far as it goes, and the tube is closed."""

    SHARE = 0.9

    @pytest.fixture
    def weak(self) -> Iterator[_WeakGrid]:
        made = _WeakGrid(self.SHARE)
        with virtual_timebase(made.session):
            made.open()
            yield made

    def test_a_scan_asked_to_start_deeper(self, weak: _WeakGrid) -> None:
        points = run_scan(weak.link, ScanSettings(
            ua=ScanRange(150.0, 200.0, 50.0), ug1=ScanRange(-24.0, -8.0, 8.0), ug2=ScanRange(200.0, 200.0, 0.0),
            uh=UH_V, ih=0.0, calibration=weak.calibration, ia_samples=1, pa_max_w=PA_MAX_W), progress=None)
        assert len(points) == 6

    def test_a_bias_of_a_health_test(self, weak: _WeakGrid) -> None:
        test = a_run(weak.link, ug1=-8.0, calibration=weak.calibration)
        test.set_the_grid(-23.0)
        assert test.stands.told_ug1 == pytest.approx(-21.6, abs=GRID_OFF_V)

    def test_the_lock_of_a_health_test(self, weak: _WeakGrid) -> None:
        test = a_run(weak.link, ug1=-8.0, calibration=weak.calibration)
        weak.told.clear()
        test.lock_the_grid()
        assert weak.told == [WIRE_LIMIT]                # told once: it came
        assert test.stands.ug1 == pytest.approx(-21.6, abs=GRID_OFF_V)
        assert test.stands.told_ug1 == pytest.approx(-21.6, abs=0.02)
