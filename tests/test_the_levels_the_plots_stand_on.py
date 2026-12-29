"""The grid levels and the anode voltages the plots group the readings by.

Every plot, map and slice asks the same questions of a measurement: which
readings were taken at one setting, and what that setting was. Readings were
gathered from the lowest up within a fixed spread and rounded to a tenth: the
levels of a small triode stepped by two tenths went in pairs, a grid set to -8
was "-8.1", and the last short step of one curve gave its current to the column
of all the others.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pytest

from lm19.plotting.grids import (
    BETWEEN_KEY,
    anode_nominals,
    build_ia_grid,
    build_ia_grid_averaged,
    build_pa_grid,
    curves_of,
    grid_level_names,
    grid_nominals,
    nominal_key,
    shared_ua_levels,
    slice_points,
)
from lm19.plotting.grouping import build_curves_2d
from lm19.quality import clean_dead_points, detect_dead_data

# ── module local constants ──
FIXTURES = Path(__file__).resolve().parent / "spice_test_data" / "converted"
UA_V = tuple(range(50, 251, 50))


def _off(ug1: float, turn: int) -> float:
    """What the tester reads for a setting of the grid: a few hundredths of a
    volt deeper, by the level and by the reading."""
    return round(ug1 - 0.03 - 0.01 * (round(abs(ug1) * 5) % 4) - 0.01 * (turn % 2), 2)


def _family(grids: Sequence[float], uas: Sequence[float] = UA_V, *, as_read: bool = True,
            screens: Sequence[float] = (0.0,)) -> List[Dict]:
    """An ECC83: 1.2 mA at 250 V and -2 V."""
    return [{"ua": float(ua), "ug1": _off(ug1, turn) if as_read else ug1, "ug2": screen,
             "ia": 1.8 * max(0.0, ua / 100.0 + ug1 + 0.75) ** 1.5, "ig2": 0.5}
            for screen in screens for ug1 in grids for turn, ua in enumerate(uas)]


def _names(points: List[Dict]) -> List[float]:
    return sorted(grid_level_names(points, grid_nominals(points)).values())


class TestTheGridLevelsOfAMeasurement:

    @pytest.mark.parametrize("grids", [
        (-3.0, -2.0, -1.0), (-2.0, -1.5, -1.0, -0.5), (-1.0, -0.75, -0.5, -0.25),
        (-1.0, -0.8, -0.6, -0.4, -0.2), (-0.4, -0.2)],
        ids=["a volt", "a half", "a quarter", "two tenths", "two levels"])
    @pytest.mark.parametrize("screens", [(0.0,), (150.0, 250.0)], ids=["a triode", "two screens"])
    def test_are_as_many_as_were_set_and_called_as_they_were_set(
            self, grids: Tuple[float, ...], screens: Tuple[float, ...]) -> None:
        points = _family(grids, screens=screens)
        assert _names(points) == list(grids)
        curves = curves_of([p for p in points if p["ug2"] == screens[0]])
        assert [len(curve) for curve in curves.values()] == [len(UA_V)] * len(grids)

    def test_a_curve_taken_twice_is_one_level(self) -> None:
        """Two readings at one anode voltage part no level that was measured
        over again."""
        points = _family((-2.0, -1.0)) + _family((-2.0, -1.0))
        assert len(grid_nominals(points)) == 2

    @pytest.mark.parametrize("settings", [(-8.2, -7.1, -6.4), (-2.05, -1.55, -1.05, -0.55)],
                             ids=["of no step", "all off a step alike"])
    def test_a_file_of_another_program_keeps_its_own(self, settings: Tuple[float, ...]) -> None:
        points = _family(settings, as_read=False)
        assert _names(points) == pytest.approx(list(settings))

    def test_a_tester_off_by_the_same_at_each_level_has_read_them(self) -> None:
        """By 4 V its converter repeats itself: the curves of a scan at -4, -8
        and -12 V were called -4.1, -8.1 and -12.1."""
        points = _family((-12.06, -8.06, -4.06), as_read=False)
        assert _names(points) == pytest.approx([-12.06, -8.06, -4.06])
        assert _names([dict(p, uh=6.2, ih=0.74) for p in points]) == [-12.0, -8.0, -4.0]

    def test_a_grid_at_zero_is_not_minus_zero(self) -> None:
        name, = grid_level_names([{"ug1": -0.03, "ua": 100.0}], [-0.03]).values()
        assert str(name) == "0.0"

    @pytest.mark.parametrize("name, lowest, highest", [
        ("triode_6P1P_real.json", -18.0, -6.0), ("triode_EL84_ER_L1_real.json", -11.0, -1.0),
        ("triode_EL84_SOVTEK_L1_real.json", -11.0, -1.0)])
    def test_real_scans_by_a_volt_are_called_by_whole_volts(
            self, name: str, lowest: float, highest: float) -> None:
        points = json.loads((FIXTURES / name).read_text(encoding="utf-8"))["points"]
        assert _names(points) == [float(v) for v in range(int(lowest), int(highest) + 1)]

    def test_a_dead_curve_two_tenths_after_a_live_one_is_found(self) -> None:
        """The protection put the last curves of a screen level out: beside a
        live curve two tenths of a volt away the first of them passed for
        live, and the cleaning took the live one away with it."""
        points = _family((-1.0, -0.8, -0.6, -0.4), screens=(250.0,))
        for p in points:
            p["ia"] = 0.05 if p["ug1"] > -0.7 else p["ia"] + 1.0
        report = detect_dead_data(points)
        ((screen, first_dead),) = report.partial_ug2_levels
        assert screen == 250.0 and first_dead == pytest.approx(-0.6, abs=0.1)
        assert report.dead_points == 2 * len(UA_V)
        left = clean_dead_points(points, report)
        assert left == [p for p in points if p["ug1"] < -0.7]

    def test_the_curves_under_the_marker_are_of_each_tube_by_itself(self) -> None:
        """The levels of one tube stand where the tenths of another do not."""
        one = [dict(p, series_id=1) for p in _family((-2.0, -1.0))]
        other = [dict(p, series_id=2) for p in _family((-1.8, -1.6, -1.4, -1.2))]
        named = {1: set(), 2: set()}
        for curve in build_curves_2d(one + other, track_sids={1, 2}):
            named[curve.extra["series_id"]].add(float(curve.extra["Ug1"][0]))
        assert named == {1: {-2.0, -1.0}, 2: {-1.8, -1.6, -1.4, -1.2}}

    def test_nor_do_they_part_a_curve_whose_readings_wander(self) -> None:
        """A tenth from one another are readings of one level of this tube, and
        levels of that one."""
        wanders = [{"ua": ua, "ug1": ug1, "ug2": 0.0, "ia": ua / 50.0, "series_id": 1}
                   for ua, ug1 in ((100.0, -2.10), (150.0, -2.04), (200.0, -1.98))]
        close = [{"ua": ua, "ug1": ug1, "ug2": 0.0, "ia": ua / 50.0 + ug1, "series_id": 2}
                 for ug1 in (-2.1, -2.0, -1.9) for ua in (100.0, 150.0, 200.0)]
        curves = build_curves_2d(wanders + close, track_sids={1, 2})
        points_of = {sid: sorted(len(curve.x) for curve in curves if curve.extra["series_id"] == sid) for sid in (1, 2)}
        assert points_of == {1: [3], 2: [3, 3, 3]}


# Three curves on a common row of voltages; the second goes on by a short step
# past the last of them, the third ends short of it.
_ROW = (150.0, 160.0, 170.0, 180.0, 190.0)
_SHORT = {-4.0: _ROW, -3.0: (*_ROW, 192.0), -2.0: (150.0, 160.0, 170.0, 180.0, 188.0)}


def _with_short_steps() -> List[Dict]:
    return [{"ua": ua, "ug1": ug1, "ug2": 0.0, "ia": ua / 10.0 + 5.0 * ug1}
            for ug1, uas in _SHORT.items() for ua in uas]


class TestAShortStepBesideAColumn:

    def test_the_columns_stand_where_most_curves_were_measured(self) -> None:
        points = _with_short_steps()
        assert anode_nominals(points) == [*_ROW[:-1], 188.0, 190.0, 192.0]

    def test_the_readings_of_a_setting_are_one_column_at_even_steps(self) -> None:
        """The tester drops the fraction of a volt: 199 on one curve, 200 on
        the next. Named by the reading most curves share, the columns stood
        now ten volts apart, now eleven."""
        # (at every other setting most curves read the whole volt, and at least
        # one of them a volt less everywhere)
        points = [{"ua": float(ua - (n == 1 or (ua % 20 == 0 and n < 4))), "ug1": -1.0 * n, "ia": 1.0}
                  for n in range(1, 5) for ua in range(100, 201, 10)]
        steps = np.diff(anode_nominals(points))
        assert len(steps) == 10 and set(steps) == {10.0}

    @pytest.mark.parametrize("build, of_ia", [
        (build_ia_grid, 1.0), (build_ia_grid_averaged, 1.0), (build_pa_grid, None)],
        ids=["the slopes", "the current", "the power"])
    def test_a_cell_holds_the_reading_of_its_own_voltage(self, build: object, of_ia: object) -> None:
        """190 V held the 50.8 mA read at 192, and Gm and Rp beside it were
        those of no tube."""
        grid = build(_with_short_steps())
        cells = grid["ia_grid"] if of_ia else grid["pa_grid"]
        columns = {ua: column for column, ua in enumerate(grid["ua_vals"])}
        rows = {ug1: grid["ug1_vals"].index(nominal_key(ug1, grid["ug1_vals"])) for ug1 in _SHORT}
        for p in _with_short_steps():
            expected = p["ia"] if of_ia else p["ua"] * p["ia"] / 1000.0
            assert cells[rows[p["ug1"]], columns[p["ua"]]] == pytest.approx(expected), p

    def test_a_slice_reads_a_curve_once(self) -> None:
        """With both the setting and the short step past it, the slice had two
        currents at one grid voltage."""
        points = _with_short_steps()
        levels = shared_ua_levels(points, at_least=2)
        assert levels == list(_ROW)
        at_the_last = [p for p in slice_points(points, levels) if abs(p["ua"] - 190.0) < 2.0]
        assert [(p["ug1"], p["ua"]) for p in at_the_last] == [(-4.0, 190.0), (-3.0, 190.0)]
        assert not any(p.get(BETWEEN_KEY) for p in at_the_last)

    def test_between_its_points_a_curve_is_read_on_the_line(self) -> None:
        points = _with_short_steps()
        read = {p["ug1"]: p for p in slice_points(points, [185.0])}
        assert read[-4.0]["ia"] == pytest.approx(18.5 - 20.0) and read[-4.0][BETWEEN_KEY]
        assert read[-2.0]["ia"] == pytest.approx(18.5 - 10.0)
