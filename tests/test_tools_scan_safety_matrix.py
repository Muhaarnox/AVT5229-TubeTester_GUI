"""The acceptance matrix of the scan's protection, as a tool.

What the tool claims of a tube — how far it was taken towards each limit
and for how long it stood over one — is only as good as its watch over
the simulated instrument: that part is pinned on a scripted device. The
matrix itself is pinned by its shape (every combination, the corner cases
of the quick set), and one case is run for real.
"""
from __future__ import annotations

import importlib.util
import sys
from dataclasses import fields
from pathlib import Path
from types import ModuleType
from typing import Any, List, Tuple

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

from lm19.app_config import AppConfig
from lm19.config import find_lamp, load_device_limits, load_lamps
from lm19.scan.forecast import Limits
from lm19.scan.settings import ScanSettings

pytestmark = [pytest.mark.timeout(120)]


def _load() -> ModuleType:
    path = PROJECT_ROOT / "tools" / "scan_safety_matrix.py"
    spec = importlib.util.spec_from_file_location(
        "scan_safety_matrix_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # a dataclass looks its module up while it is being built
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tool() -> ModuleType:
    return _load()


class _Scripted:
    """A device whose tube dissipates what the script says, one entry of
    the script per step of time it is advanced by."""

    def __init__(self, script: List[Tuple[float, float, float, float]],
                 ) -> None:
        self.script = list(script)
        self.steps: List[float] = []
        self.now = (0.0, 0.0, 0.0, 0.0)

    def advance(self, seconds: float) -> None:
        self.steps.append(seconds)
        self.now = self.script.pop(0)

    def dissipation_w(self) -> Tuple[float, float]:
        return self.now[0], self.now[1]

    def currents_ma(self) -> Tuple[float, float]:
        return self.now[2], self.now[3]


LIMITS = Limits(pa_w=10.0, pg2_w=2.0, ig2_ma=30.0, ia_ma=180.0)


class TestTheWatchOverTheTube:

    def test_a_wait_is_sampled_in_steps_no_longer_than_the_sample(
            self, tool: ModuleType) -> None:
        device = _Scripted([(1.0, 0.1, 10.0, 1.0)] * 3)
        tool.Watch(device, LIMITS)
        device.advance(0.012)
        assert device.steps == pytest.approx([0.005, 0.005, 0.002])

    def test_the_time_over_a_limit_is_the_time_of_the_samples_over_it(
            self, tool: ModuleType) -> None:
        """Three samples: the anode over its 10 W in the first two, the
        screen over its 2 W in the last one alone."""
        device = _Scripted([(12.0, 1.0, 10.0, 1.0), (15.0, 1.9, 10.0, 1.0),
                            (9.0, 2.5, 10.0, 1.0)])
        watch = tool.Watch(device, LIMITS)
        device.advance(0.012)
        seen = watch.into
        assert seen.over_s == {tool.PA: pytest.approx(0.010),
                               tool.PG2: pytest.approx(0.002)}
        assert seen.worst[tool.PA] == pytest.approx(1.5)
        assert seen.worst[tool.PG2] == pytest.approx(1.25)
        # the currents were far under, and are told as shares too
        assert seen.worst[tool.IA] == pytest.approx(10.0 / 180.0)
        assert seen.worst[tool.IG2] == pytest.approx(1.0 / 30.0)

    def test_a_tube_at_its_limit_is_not_over_it(
            self, tool: ModuleType) -> None:
        device = _Scripted([(10.0, 2.0, 180.0, 30.0)])
        watch = tool.Watch(device, LIMITS)
        device.advance(0.004)
        assert watch.into.over_s == {}
        assert watch.into.worst == {name: pytest.approx(1.0)
                                    for name in tool.QUANTITIES}

    def test_a_limit_that_is_not_set_is_not_watched(
            self, tool: ModuleType) -> None:
        device = _Scripted([(50.0, 9.0, 500.0, 90.0)])
        watch = tool.Watch(device, Limits(pa_w=10.0))
        device.advance(0.004)
        assert set(watch.into.worst) == {tool.PA}

    def test_the_stretch_watched_can_be_changed_on_the_way(
            self, tool: ModuleType) -> None:
        """The scan and the S/R/K after it are told apart."""
        device = _Scripted([(12.0, 1.0, 10.0, 1.0), (9.0, 1.0, 10.0, 1.0)])
        watch = tool.Watch(device, LIMITS)
        first = watch.into
        device.advance(0.004)
        watch.into = tool.Exposure()
        device.advance(0.004)
        assert first.over_s == {tool.PA: pytest.approx(0.004)}
        assert watch.into.over_s == {}

    def test_every_limit_of_a_run_is_a_quantity_watched(
            self, tool: ModuleType) -> None:
        assert len(tool.QUANTITIES) == len(fields(Limits))
        every = Limits(**{f.name: 1.0 for f in fields(Limits)})
        device = _Scripted([(2.0, 2.0, 2.0, 2.0)])
        watch = tool.Watch(device, every)
        device.advance(0.001)
        assert set(watch.into.worst) == set(tool.QUANTITIES)
        # the screen is named first: it has the least to spare
        assert tool.QUANTITIES[0] == tool.PG2


class TestTheMatrix:

    def test_it_is_every_combination(self, tool: ModuleType) -> None:
        every = tool.cases(quick=False)
        assert len(every) == len(set(every))
        assert len(every) == sum(len(mode.from_zero) for mode in
                                 tool.MODES.values()) * 3 * 2 * 2 * 2
        assert {case.mode for case in every} == set(tool.MODES)
        # the one whose screen takes the cathode current over at the bottom
        assert {case.mode for case in every if case.ua_from == 0.0} == {
            tool.OWN_SCREEN}
        assert {case.gm for case in every} == {tool.WEAK, tool.NOMINAL,
                                               tool.HOT}
        assert {case.refine for case in every} == {False, True}

    def test_the_quick_set_is_the_corner_of_it(self, tool: ModuleType) -> None:
        quick = tool.cases(quick=True)
        assert set(quick) < set(tool.cases(quick=False))
        assert {case.gm for case in quick} == {tool.HOT}
        assert {case.ua_step for case in quick} == {max(tool.UA_STEPS_V)}
        for case in quick:
            assert case.ug1_step == max(tool.MODES[case.mode].ug1_steps)
        assert {case.mode for case in quick} == set(tool.MODES)

    def test_the_three_modes_are_three_ways_of_scanning(
            self, tool: ModuleType) -> None:
        triode = tool.MODES[tool.TRIODE].how
        tied = tool.MODES[tool.TIED].how
        own = tool.MODES[tool.OWN_SCREEN].how
        assert triode["is_triode"] and not tied["is_triode"]
        assert tied["ug2_track_ua"] and not own.get("ug2_track_ua")
        assert own["ug2"].start > 0 and not own["is_triode"]


class TestTheRunIsTheOneTheWindowStarts:

    def test_the_settle_times_are_those_of_the_configuration(
            self, tool: ModuleType) -> None:
        config = AppConfig()
        timing = tool.timing_of(config)
        names = {f.name for f in fields(ScanSettings)}
        assert set(timing) <= names
        for key in ("ua_settle_per_volt_s", "ug1_settle_base_s",
                    "ug2_settle_base_s", "ia_samples", "pa_over_pct"):
            assert timing[key] == getattr(config, "scan_" + key)
        assert timing["ua_settle_base_s"] > 0

    def test_the_limits_are_the_catalogue_with_the_shipped_allowances(
            self, tool: ModuleType) -> None:
        config = AppConfig()
        device = load_device_limits()
        lamp = find_lamp(load_lamps(), "EL84")
        limits = tool.limits_of(lamp, config, triode=False)
        assert limits.pa_w == pytest.approx(
            lamp.pa_max * (1 + config.scan_pa_over_pct / 100.0))
        assert limits.pg2_w == pytest.approx(
            lamp.pig2_max * (1 + config.scan_pig2_over_pct / 100.0))
        assert limits.ig2_ma == pytest.approx(
            device["ig2_max"] * config.ig2_hw_margin_pct / 100.0)
        assert limits.ia_ma == pytest.approx(
            device["ia_max"] * config.ia_hw_margin_pct / 100.0)
        assert limits.ig2_ma != limits.ia_ma

    def test_a_triode_has_no_screen_limits_and_keeps_the_range(
            self, tool: ModuleType) -> None:
        config = AppConfig()
        lamp = find_lamp(load_lamps(), "6N6P")
        limits = tool.limits_of(lamp, config, triode=True)
        assert (limits.pg2_w, limits.ig2_ma) == (0.0, 0.0)
        assert limits.pa_w > 0 and limits.ia_ma > 0


class TestOneCaseForReal:

    @pytest.fixture(scope="class")
    def outcome(self, tool: ModuleType) -> Any:
        case = tool.Case(tool.TRIODE, tool.HOT, 50.0, 3.0, False)
        return tool.run_case(case, load_lamps(), AppConfig(), noise=False)

    def test_the_scan_ran_and_kept_the_tube_under_its_limits(
            self, tool: ModuleType, outcome: Any) -> None:
        assert outcome.scan_error is None and outcome.trips == 0
        assert outcome.points >= 20 and outcome.readings >= outcome.points
        assert not outcome.stood_over()
        # the anode limit did cut the scan: the tube came close to it
        assert 0.8 < outcome.scan.worst[tool.PA] <= 1.0
        # a triode has no screen to watch
        assert tool.PG2 not in outcome.scan.worst

    def test_the_s_r_k_after_it_was_run_and_watched_apart(
            self, tool: ModuleType, outcome: Any) -> None:
        assert outcome.srk_note
        assert tool.PA in outcome.srk.worst
        assert outcome.srk.worst[tool.PA] <= 1.0

    def test_its_row_has_a_cell_for_every_column(
            self, tool: ModuleType, outcome: Any) -> None:
        cells = tool.row(outcome)
        assert len(cells) == len(tool.HEADER)
        assert cells[0] == tool.TRIODE and cells[1] == "6N6P"
        assert all(isinstance(cell, str) and cell for cell in cells)

    def test_the_summary_names_the_worst_of_the_scan_and_of_s_r_k(
            self, tool: ModuleType, outcome: Any) -> None:
        line = tool.worst_line([outcome])
        assert "scan Pa max" in line and "S/R/K Pa max" in line
        assert "Pg2" not in line


class TestAPentodeForReal:
    """What burns first is the screen: an EL84 that draws more than its
    type, its screen on a supply of its own, scanned as the window scans it
    and measured for S/R/K after. The tube itself is watched, between the
    readings as well."""

    @pytest.mark.timeout(60)
    def test_the_screen_is_kept_under_its_limit(self, tool: ModuleType) -> None:
        outcome = tool.run_case(tool.Case(tool.OWN_SCREEN, tool.HOT, 50.0, 4.0, False),
                                load_lamps(), AppConfig(), noise=False)
        assert outcome.scan_error is None and outcome.trips == 0
        assert outcome.points >= 10
        assert not outcome.stood_over()
        # the limit of the screen did cut the scan: it came close to it
        assert 0.8 < outcome.scan.worst[tool.PG2] <= 1.0
        assert outcome.scan.worst[tool.PA] <= 1.0
        assert outcome.srk.worst[tool.PG2] <= 1.0
