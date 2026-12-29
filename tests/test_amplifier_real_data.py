"""Scans of real tubes in an amplifier stage.

The curves of a real tube are uneven: the readings of one grid level lie a few
millivolts apart, a hot curve ends where the device cut it, a reading may stand
on the load line itself. The figures of a stage read off such a scan are held
to the same curves crossed by hand; the model fitted to a scan -- to the curves
it was fitted to.

The scans live in ``tests/spice_test_data/converted/``; those of the user are
never read by a test.
"""

from __future__ import annotations

from typing import Dict, List, NamedTuple, Tuple

import numpy as np
import pytest

from lm19.amplifier import (
    ResistiveLoadLine,
    compute_distortion,
    compute_stage_params,
    find_intersections,
)
from lm19.constants import TOPOLOGY_PENTODE
from lm19.tube_sim import fit_koren

from tests._fixtures import screen_current, stage_of
from tests._real_data import EL84_PENTODE_FILES, real_points

# ── module local constants ──
UB_V = 250.0
# readings of one grid level stand closer than this, two levels farther
LEVEL_V = 0.05
# the screen of a scan wanders by tenths of a volt around its level
SCREEN_V = 10.0


class _Scan(NamedTuple):
    """A scan of a real tube in a stage with a resistor in the anode."""
    file: str
    ra: float
    bias: float
    swing: float
    screen: float = 0.0

    @property
    def line(self) -> ResistiveLoadLine:
        return ResistiveLoadLine(UB_V, self.ra)

    @property
    def points(self) -> List[Dict]:
        return [p for p in real_points(self.file)
                if not self.screen or abs(p["ug2"] - self.screen) < SCREEN_V]

    def curves(self, current: str) -> List[Tuple[float, np.ndarray, np.ndarray]]:
        """Of each grid level: its voltage, the anode voltages and a current."""
        levels: List[List[Dict]] = []
        for p in sorted(self.points, key=lambda p: p["ug1"]):
            if not levels or p["ug1"] - levels[-1][-1]["ug1"] > LEVEL_V:
                levels.append([])
            levels[-1].append(p)
        return [(float(np.mean([p["ug1"] for p in level])),
                 *np.array(sorted((p["ua"], p[current]) for p in level)).T) for level in levels]

    def by_hand(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Where the curves meet the line: the grid level, the anode voltage
        and the current of each, between the two readings around it."""
        met = []
        for grid, ua, ia in self.curves("ia"):
            over = ia - (UB_V - ua) / self.ra
            at = np.flatnonzero((over[:-1] <= 0.0) & (over[1:] > 0.0))
            if at.size:
                low = at[0]
                share = -over[low] / (over[low + 1] - over[low])
                volts = ua[low] + share * (ua[low + 1] - ua[low])
                met.append((grid, volts, (UB_V - volts) / self.ra))
        grid, volts, current = np.array(met).T
        return grid, volts, current


EL84_SCANS = [_Scan(file, 5.0, -9.0, 1.5, screen)
              for file in EL84_PENTODE_FILES for screen in (125.0, 150.0, 175.0, 200.0, 225.0)]
# The curve of this tube at -8 V steps by 7 % where the instrument changes its
# range, just beside the rest point: the slopes there are those of the step.
STEPPED = _Scan("pentode_EL84_SOVTEK_L1_real.json", 5.0, -9.0, 1.5, 200.0)
SCANS = EL84_SCANS + [_Scan("triode_ecc82_datasheet.json", 10.0, -8.0, 4.0),
                      _Scan("triode_300B_curvetracedata.json", 10.0, -50.0, 20.0)]


@pytest.mark.parametrize("scan", SCANS, ids=lambda s: f"{s.file.split('.')[0]}-{s.screen:.0f}")
class TestTheCurvesOfARealTube:

    def test_the_crossings(self, scan: _Scan) -> None:
        crossings = find_intersections(scan.points, scan.line)
        for name, wanted, within in zip(("ug1", "ua", "ia"), scan.by_hand(), (0.005, 1e-6, 1e-6)):
            assert [p[name] for p in crossings] == pytest.approx(list(wanted), abs=within)

    def test_five_ordinates(self, scan: _Scan) -> None:
        """The harmonics of the five currents a quarter of the swing apart,
        read off the crossings by straight lines."""
        read = compute_distortion(find_intersections(scan.points, scan.line),
                                  ug1_bias=scan.bias, half_swing=scan.swing)
        grid, _, current = scan.by_hand()
        top, above, rest, below, bottom = (
            float(np.interp(scan.bias + share * scan.swing, grid, current))
            for share in (1.0, 0.5, 0.0, -0.5, -1.0))
        first = (top + above - below - bottom) / 3.0
        # to two counts of the instrument where the tube is all but cut off
        assert read["ia_0"] == pytest.approx(rest, rel=0.005, abs=0.02)
        assert read["pout_mw"] == pytest.approx((top - bottom) ** 2 * scan.ra / 8.0, rel=0.01)
        assert read["hd2"] == pytest.approx(
            100.0 * abs(top + bottom - 2.0 * rest) / 4.0 / first, abs=0.3)
        assert read["hd3"] == pytest.approx(
            100.0 * abs(top - 2.0 * above + 2.0 * below - bottom) / 6.0 / first, abs=0.3)

    def test_the_gain(self, scan: _Scan) -> None:
        """Worked out from the slopes of the tube, it is how fast the anode
        moves along the load line."""
        stage = compute_stage_params(find_intersections(scan.points, scan.line), scan.line,
                                     ug1_bias=scan.bias, points=scan.points)
        grid, volts, _ = scan.by_hand()
        near = np.argsort(abs(grid - scan.bias))[:4]
        slope = np.polyval(np.polyder(np.polyfit(grid[near] - scan.bias, volts[near], 3)), 0.0)
        assert stage["gain"] == pytest.approx(-slope, rel=0.25 if scan == STEPPED else 0.12)


@pytest.mark.parametrize("file", EL84_PENTODE_FILES)
def test_the_model_fitted_to_a_scan_is_that_tube(file: str) -> None:
    """In a stage with the screen at 200 V the model rests, amplifies and
    distorts as the curves it was fitted to."""
    scan = _Scan(file, 5.0, -9.0, 2.0, 200.0)
    crossings = find_intersections(scan.points, scan.line)
    read = compute_distortion(crossings, ug1_bias=scan.bias, half_swing=scan.swing)
    slopes = compute_stage_params(crossings, scan.line, ug1_bias=scan.bias, points=scan.points)
    model = fit_koren(real_points(file), TOPOLOGY_PENTODE).model
    wanted = stage_of(model, UB_V, scan.ra, scan.bias, scan.swing, ug2=scan.screen)
    assert read["ia_0"] == pytest.approx(wanted["ia_0"], rel=0.05)
    assert read["pout_mw"] == pytest.approx(wanted["pout_mw"], rel=0.2)
    assert read["thd"] == pytest.approx(wanted["thd"], abs=2.5)
    assert slopes["gm"] == pytest.approx(wanted["gm"], rel=0.2)


@pytest.mark.parametrize("bias", [-7.0, -7.5])
@pytest.mark.parametrize("file", EL84_PENTODE_FILES)
def test_the_screen_current_at_rest(file: str, bias: float) -> None:
    """By a level and between two: the current of the rest point, not of the
    hotter level a volt away."""
    scan = _Scan(file, 5.0, bias, 2.0, 200.0)
    for rest in (100.0, 160.0, 205.0):
        read = [(grid, np.interp(rest, ua, ig2)) for grid, ua, ig2 in scan.curves("ig2")
                if ua[0] <= rest <= ua[-1]]
        assert screen_current(scan.points, ug1_q=bias, ua_q=rest,
                                 ug2_filter=scan.screen) == pytest.approx(
            float(np.interp(bias, *zip(*read))), rel=0.01)
