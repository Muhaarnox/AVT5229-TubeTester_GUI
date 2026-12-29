"""A tube whose grid is shorted to the cathode: told -24 V, the grid reads
0 V, and the instrument raises no fault of its own.

With the anode and the screen on it the tube is wide open. A Health test of
an EL84 stood at 25 W of its 12 for a quarter of a minute before its first
reading, and a scan went through its curves so. Nothing is put on over such a
grid, what stands is taken off, and the user is told what it is.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Type
from unittest.mock import MagicMock

import pytest
from PySide6.QtWidgets import QApplication

from app.srk_widget import SrkWorker
from app.workers import HealthWorker, ScanWorker
from i18n_setup import t
from lm19 import health
from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.config import find_lamp, load_lamps
from lm19.constants import GRID_NOT_HELD_V, TOPOLOGY_PENTODE, TOPOLOGY_TRIODE
from lm19.health_events import (
    HEALTH_EVENT_LIVE_POINT,
    HEALTH_EVENT_OP_RAMP,
    HEALTH_EVENT_UH80_STABILIZING,
)
from lm19.health_refs import REFERENCE_KIND_DATASHEET, resolve_reference
from lm19.scan import ScanRange, ScanSettings, run_scan
from lm19.scan.events import ScanQuestion
from lm19.scan.exceptions import GridNotHeldError, OutputNotThereError
from lm19.scan.io import end_over_an_open_grid
from lm19.simulator.faults import FaultInjection
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import virtual_timebase
from lm19.simulator.tube import SpecimenSpec
from lm19.srk import SrkSettings, fit_zone_to_limits, measure_srk
from tests._health_rig import a_run
from tests._sim_rig import quick_link

PENTODE, TRIODE = "EL84", "6N6P"
# ... and one that gives little with its grid open: over an EL84 the tester
# trips by itself before anybody has looked, and says nothing of the program.
SMALL = "EF86"
UH_V = 6.3
LOCK_V = -24.0
# where each is measured: what its supplies give, and the bias
AT: Dict[str, Dict[str, Any]] = {
    PENTODE: dict(ua=180.0, ug1=(-10.0, -8.0), ug2=200.0), TRIODE: dict(ua=180.0, ug1=(-10.0, -8.0), ug2=0.0),
    SMALL: dict(ua=180.0, ug1=(-3.0, -2.0), ug2=100.0)}


class _Tester:
    """A simulated tester with a warm tube in it, and what it was told."""

    def __init__(self, tube: str) -> None:
        self.tube = tube
        self.session = SimulatorSession()
        self.session.set_noise(False)
        self.session.insert(tube, SpecimenSpec("the tube"))
        self.told: List[Tuple[str, int]] = []

    def open(self, grid_at: Optional[float]) -> None:
        self.link = quick_link(self.session)
        tell = self.link.set_param

        def told(name: str, value: int, delay: Optional[float] = None) -> None:
            self.told.append((name, value))
            tell(name, value, delay)

        self.link.set_param = told
        self.link.set_param("Uh", round(UH_V * 10))
        self.settle()
        self.short(grid_at)
        self.settle()

    def settle(self) -> None:
        self.session.device.advance(60.0)

    def short(self, grid_at: Optional[float]) -> None:
        self.session.set_faults(FaultInjection(grid_held_at_v=grid_at))

    def supplies(self) -> Tuple[float, float]:
        self.settle()
        there = self.session.device.state().true
        return there["Ua"], there["Ug2"]


def _scan(tester: _Tester, **over: Any) -> List[Dict]:
    asked: Dict[str, Any] = dict(
        ua=ScanRange(100.0, 200.0, 50.0), ug1=ScanRange(-12.0, -8.0, 2.0), ug2=ScanRange(200.0, 200.0, 0.0),
        uh=UH_V, ih=0.0, calibration=CalibrationData(), ia_samples=1, pa_max_w=12.0, pig2_max_w=2.0)
    if tester.tube == TRIODE:
        asked.update(is_triode=True, ug2=ScanRange(0.0, 0.0, 0.0), pa_max_w=4.8, pig2_max_w=0.0)
    asked.update(over)
    return run_scan(tester.link, ScanSettings(**asked), on_comm_error=_nobody_is_asked)


def _nobody_is_asked(question: ScanQuestion) -> str:
    raise AssertionError(f"asked whether to go on: {question.message}")


def _srk_settings(tester: _Tester, **over: Any) -> SrkSettings:
    at = AT[tester.tube]
    return SrkSettings(**{**dict(
        ua_min=160.0, ua_max=200.0, ug1_min=at["ug1"][0], ug1_max=at["ug1"][1], ug2=at["ug2"], samples=1,
        calibration=CalibrationData(), is_triode=tester.tube == TRIODE, uh=UH_V, pa_limit_w=12.0), **over})


def _srk(tester: _Tester, **over: Any) -> None:
    fit = fit_zone_to_limits(tester.link, _srk_settings(tester, **over))
    measure_srk(tester.link, fit.settings)


def _health_of(tester: _Tester, **config: Any) -> Dict[str, Any]:
    lamp = find_lamp(load_lamps(), tester.tube)
    mode = TOPOLOGY_TRIODE if lamp.is_triode else TOPOLOGY_PENTODE
    at = AT[tester.tube]
    return dict(
        client=tester.link, lamp=lamp, calibration=CalibrationData(), lamp_id="L1", name="",
        reference_mode=REFERENCE_KIND_DATASHEET, emission_enabled=False, warmup_s=0,
        reference=resolve_reference(REFERENCE_KIND_DATASHEET, tester.tube, "L1", None, lamp, tube_mode=mode),
        measurement_plan={"op": {"ua": at["ua"], "ug1": at["ug1"][1], "ug2": min(at["ua"], at["ug2"]),
                                 "uh": UH_V, "ih": 0.0}})


def _health(tester: _Tester) -> None:
    health.run_health_test(cfg=AppConfig(), **_health_of(tester))


RUNS: Dict[str, Tuple[str, Callable[[_Tester], Any]]] = {
    "a scan": (PENTODE, _scan),
    "a scan, the screen tied": (PENTODE, lambda tester: _scan(tester, ug2_track_ua=True)),
    "a scan of a triode": (TRIODE, _scan),
    "a scan with no limit set": (PENTODE, lambda tester: _scan(tester, pa_max_w=0.0, pig2_max_w=0.0)),
    "S/R/K": (PENTODE, _srk),
    "S/R/K with no limit set": (PENTODE, lambda tester: _srk(tester, pa_limit_w=0.0)),
    "S/R/K of a triode": (TRIODE, _srk),
    "a Health test": (PENTODE, _health),
    "a Health test of a triode": (TRIODE, _health),
}


@pytest.fixture
def made(request: pytest.FixtureRequest) -> Iterator[Callable[..., _Tester]]:
    opened: List[Any] = []

    def make(tube: str, grid_at: Optional[float] = 0.0) -> _Tester:
        tester = _Tester(tube)
        clock = virtual_timebase(tester.session)
        clock.__enter__()
        opened.append(clock)
        tester.open(grid_at)
        return tester

    yield make
    for clock in reversed(opened):
        clock.__exit__(None, None, None)


@pytest.mark.parametrize("left_on", [False, True], ids=["from rest", "with the outputs of Manual on"])
@pytest.mark.parametrize("name", RUNS)
def test_nothing_is_put_on_over_it(made: Callable[..., _Tester], name: str, left_on: bool) -> None:
    tube, run = RUNS[name]
    tester = made(tube)
    if left_on:
        tester.link.set_param("Ua", 120)
        tester.link.set_param("Ug2", 80)
        tester.settle()
    tester.told.clear()
    with pytest.raises(GridNotHeldError) as refused:
        run(tester)
    assert [(output, value) for output, value in tester.told if output in ("Ua", "Ug2") and value > 0] == []
    assert [output for output, value in tester.told if value == 0][-2:] == ["Ug2", "Ua"]
    assert tester.supplies() == (0.0, 0.0)
    assert refused.value.reads == pytest.approx(0.0, abs=0.01)
    assert refused.value.told <= -8.0


@pytest.mark.parametrize("name, refused, words", [
    ("a scan", None, ""),
    ("S/R/K", OutputNotThereError, r"^Ug1 .*: target=-24\.00, actual=-22\."),
    ("a Health test", OutputNotThereError, r"^Ug1 .*: target=-8\.00, actual=-22\.")])
def test_a_bias_that_is_held_nearly_is_held(
        made: Callable[..., _Tester], name: str, refused: Optional[Type[Exception]], words: str) -> None:
    """An instrument that is not calibrated is off by tenths of a volt at
    -24 V: no reason to refuse a tube. Past two volts it is one.

    This grid does not follow the bias of the run either. A scan tells of it
    in its summary and goes through; S/R/K, narrower about where its grid
    stands, and a Health test each end with a word of their own on that."""
    tube, run = RUNS[name]
    near = LOCK_V + GRID_NOT_HELD_V
    with pytest.raises(GridNotHeldError):
        run(made(tube, near + 0.1))
    tester = made(tube, near - 0.1)
    if refused is None:
        assert len(run(tester)) == 3 * 3
    else:
        with pytest.raises(refused, match=words):
            run(tester)


class TestOneThatShortsOnTheWay:
    """... with the heat of the run. Read on, such a tube is a strong one: a
    Health test called it so, and kept it for a reference."""

    @pytest.mark.parametrize("points", [1, 4, 8])
    def test_a_scan_ends_at_its_next_reading(self, made: Callable[..., _Tester], points: int) -> None:
        tester = made(SMALL, None)
        taken: List[Dict] = []

        def said(event: Dict) -> None:
            if "ua" in event and "ug1" in event and "event" not in event:
                taken.append(event)
                if len(taken) == points:
                    tester.short(0.0)

        with pytest.raises(GridNotHeldError):
            run_scan(tester.link, ScanSettings(
                ua=ScanRange(60.0, 100.0, 20.0), ug1=ScanRange(-3.0, -1.0, 1.0), ug2=ScanRange(0.0, 0.0, 0.0),
                ug2_track_ua=True, uh=UH_V, ih=0.0, calibration=CalibrationData(), ia_samples=1),
                progress=said, on_comm_error=_nobody_is_asked)
        assert len(taken) == points
        assert tester.supplies() == (0.0, 0.0)

    @pytest.mark.parametrize("corner", [1, 2, 3])
    def test_s_r_k_end_at_the_next_corner(self, made: Callable[..., _Tester], corner: int) -> None:
        tester = made(SMALL, None)
        with pytest.raises(GridNotHeldError):
            measure_srk(tester.link, _srk_settings(tester),
                        progress=lambda done, _total: tester.short(0.0) if done == corner else None)
        assert tester.supplies() == (0.0, 0.0)

    def test_s_r_k_end_while_the_zone_is_fitted(self, made: Callable[..., _Tester]) -> None:
        """The anode on its way up, the grid not told anything more."""
        tester = made(SMALL, None)
        tell = tester.link.set_param

        def told(name: str, value: int, delay: Optional[float] = None) -> None:
            tell(name, value, delay)
            if name == "Ua" and value > 165:
                tester.told.clear()
                tester.short(0.0)

        tester.link.set_param = told
        with pytest.raises(GridNotHeldError):
            fit_zone_to_limits(tester.link, _srk_settings(tester))
        # at the reading there: nothing was tried after it
        assert tester.told == [("Ug2", 0), ("Ua", 0)]
        assert tester.supplies() == (0.0, 0.0)

    @pytest.mark.parametrize("moment", [
        "ramp", "op", health.STEP_BIAS_SERVO, "srk_s1", "srk_s2", "srk_r3", "srk_r4", "srk_sg2_5", "srk_sg2_6",
        "emission_100", "waiting"])
    def test_a_health_test_ends_at_its_next_reading(self, made: Callable[..., _Tester], moment: str) -> None:
        tester = made(SMALL, None)
        after: List[str] = []

        def said(event: Dict) -> None:
            now = {HEALTH_EVENT_OP_RAMP: "ramp", HEALTH_EVENT_UH80_STABILIZING: "waiting",
                   HEALTH_EVENT_LIVE_POINT: event.get("point", {}).get("step", "")}.get(event["event"])
            if after and now:
                after.append(now)
            elif now == moment and (now != "ramp" or event["step_idx"] == 5):
                tester.short(0.0)
                after.append("shorted")

        test = _health_of(tester)
        test.update(emission_enabled=True, progress=said)
        test["measurement_plan"]["bias_servo"] = {"enabled": moment == health.STEP_BIAS_SERVO}
        with pytest.raises(GridNotHeldError):
            health.run_health_test(cfg=AppConfig(), **test)
        # no reading was taken for one of the tube (a look at a heater on its
        # way may still come while the grid goes)
        assert [one for one in after if one != "waiting"] == ["shorted"]
        assert tester.supplies() == (0.0, 0.0)


def test_a_bias_it_does_not_take_is_seen_as_it_is_set(made: Callable[..., _Tester]) -> None:
    """Before anything more is put on the tube, not at the next reading."""
    tester = made(PENTODE, None)
    run = a_run(tester.link, ug1=LOCK_V, told_ug1=LOCK_V)
    tester.link.set_param("Ua", 180)
    tester.short(0.0)
    with pytest.raises(GridNotHeldError):
        run.set_the_grid(-8.0)
    assert tester.supplies() == (0.0, 0.0)


@pytest.mark.parametrize("stood, goes_to", [(-8.0, -12.0), (-12.0, -8.0)])
def test_one_stopped_on_its_way_may_stand_at_either_end_of_it(
        made: Callable[..., _Tester], stood: float, goes_to: float) -> None:
    """A grid that had not set out for its deeper bias was called open."""
    run = a_run(made(PENTODE, None).link, ug1=stood, told_ug1=stood, stop=lambda: True)
    run.set_the_grid(goes_to)
    assert run.stands.told_ug1 == -8.0


def test_a_reading_with_an_error_of_the_tester_is_no_point_either(monkeypatch: pytest.MonkeyPatch) -> None:
    """All nine readings of a Health test go by one function: the trip of the
    protection is looked for there, before the grid the trip has closed."""
    monkeypatch.setattr("lm19.health_tester._read_measurement_point",
                        lambda *_asked: {"ua": 0.0, "ug1": LOCK_V, "ug2": 0.0, "ia": 0.0, "er": 0x02})
    with pytest.raises(RuntimeError, match="Hardware protection"):
        a_run(MagicMock(), ua=180.0, ug1=-8.0, ug2=180.0, told_ug1=-8.0).read(1)


@pytest.mark.parametrize("told, reads, refused", [
    (-24.0, -22.0, False), (-24.0, -21.9, True), (-8.0, -6.0, False), (-8.0, -5.9, True),
    (-2.0, -1.0, False), (-2.0, -0.9, True),        # half of a small bias
    (-1.5, 0.0, True), (-0.5, 0.0, True),
    (-0.5, -0.2, False), (-0.3, 0.0, False), (0.0, 0.0, False),
    (-2.0, -2.5, False), (-8.0, -24.0, False)])     # more closed than it was told
def test_how_far_open_is_let_go(told: float, reads: float, refused: bool) -> None:
    client = MagicMock()
    if refused:
        with pytest.raises(GridNotHeldError):
            end_over_an_open_grid(client, told, reads)
    else:
        end_over_an_open_grid(client, told, reads)
    assert [call.args for call in client.set_param.call_args_list] == ([("Ug2", 0), ("Ua", 0)] if refused else [])


def test_after_a_trip_the_dialog_learns_the_tube_is_not_cut_off(made: Callable[..., _Tester]) -> None:
    class _Tripped(Exception):
        payload = type("P", (), {"ug1_restore_failed": False})()

    tester = made(PENTODE)
    tester.link.set_param("Ua", 100)
    a_run(tester.link, ua=100.0, ug1=-8.0).lock_the_grid_after(_Tripped())
    assert _Tripped.payload.ug1_restore_failed is True
    assert tester.supplies() == (0.0, 0.0)


def test_the_lock_goes_out_whatever_the_calibration_says(made: Callable[..., _Tester]) -> None:
    """A correction that cannot be undone says nothing of where the grid
    stands; the command does not wait for it."""
    tester = made(PENTODE, None)
    tester.link.set_param("Ug1", 800)
    calibration = CalibrationData()
    calibration.set_channel("ug1", "set", gain=0.0, offset=0.0)
    tester.told.clear()
    a_run(tester.link, ug1=-8.0, calibration=calibration).lock_the_grid()
    assert tester.told == [("Ug1", 2400)]


class TestWhatTheUserIsTold:

    @pytest.mark.parametrize("make", [
        lambda tester: ScanWorker(tester.link, ScanSettings(
            ua=ScanRange(100.0, 200.0, 50.0), ug1=ScanRange(-12.0, -8.0, 2.0), ug2=ScanRange(200.0, 200.0, 0.0),
            uh=UH_V, ih=0.0, calibration=CalibrationData(), pa_max_w=12.0)),
        lambda tester: SrkWorker(tester.link, _srk_settings(tester)),
        lambda tester: HealthWorker(app_config=AppConfig(), **_health_of(tester))],
        ids=["a scan", "S/R/K", "a Health test"])
    def test_it_is_said_in_words(self, qapp: QApplication, made: Callable[..., _Tester],
                                 make: Callable[[_Tester], Any]) -> None:
        worker = make(made(PENTODE))
        said: List[str] = []
        worker.failed.connect(said.append)
        worker.run()
        assert said == [t("msg.Grid_not_held", told="-24.0", reads="0.0", tab=t("tab.Manual"))]
