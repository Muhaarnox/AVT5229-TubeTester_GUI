"""Measured grid levels: one curve is one level, kept as it was read.

A scan sets a grid level and reads it back with every point. Two things
went wrong with those readings on real scans, both invisible on data
that sits on a neat tenth-of-a-volt grid:

* readings of ONE level (-7.057, -7.053, -7.050 V), rounded each on its
  own, fell on both sides of a rounding boundary — one measured curve
  became two levels a tenth apart with the same current, and a fit
  through them saw a kink (30 % of distortion where there are 2 %);
* the levels themselves were rounded to a tenth, while a calibrated
  reading puts them at -9.03, -8.06, -7.05 V — the spacing between them
  came out wrong by up to a tenth of a step, and the distortion read
  between them by as much as its own size.

The ground truth here is a scan generated from a known model at levels
off the grid, read with noise: the methods on the "measured" curves are
held to the spectrum of the model itself.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytest

import lm19.amp_stage as amp_stage
from lm19.amp_engine import (
    WARN_HD_FALLBACK_5POINT,
    AmplifierEngine,
    AmpParams,
)
from lm19.amplifier import (
    TransformerLoadLine,
    build_pair_surfaces,
    build_stage_load_line,
    compute_distortion,
    find_intersections,
    interp_intersection,
    model_gm_ra,
)
from lm19.amplifier import sweeps as sweeps_module
from lm19.amplifier.stage_params import _numerical_gm_ra
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    KEY_HD3_NOT_READ,
)
from lm19.amplifier.distortion import (
    data_rest_point,
    group_curves_by_ug1,
    window_b1_probe,
)
from lm19.analysis import grid_levels, snap_grid_levels
from lm19.constants import (
    GRID_LEVEL_SPREAD_V,
    MODEL_TYPE_KOREN,
    SOURCE_MEASUREMENTS,
)
from lm19.tube_sim import quick_pentode

pytestmark = [pytest.mark.smoke_analysis]

FIXTURES = Path(__file__).resolve().parent / "spice_test_data" / "converted"
REAL_SCAN = FIXTURES / "pentode_EL84_ER_L1_real.json"
REAL_SCREEN_V = 249.0

MODEL = quick_pentode("EL84")[0]
SCREEN_V = 250.0
# setpoints as a calibrated reading shows them: 1.04 V apart, none of
# them on a tenth, and rounded to tenths spaced 1.0 and 1.1 V in turn
LEVELS = [round(-14.27 + 1.04 * k, 2) for k in range(12)]
ON_A_LEVEL = LEVELS[7]            # -6.99 V
BETWEEN_LEVELS = -7.5
# the noise of the reading, a few thousandths of a volt
NOISE = (0.0, 0.004, -0.003, 0.002, -0.004, 0.003, -0.002)


def _reading(level: float, k: int) -> float:
    return level + NOISE[k % len(NOISE)]


def _scan(levels: Optional[List[float]] = None) -> List[Dict]:
    """A scan of the model at ``levels``, each point with its own
    reading of the grid."""
    points: List[Dict] = []
    for level in levels or LEVELS:
        for k, ua in enumerate(range(0, 451, 10)):
            points.append({
                "ua": float(ua), "ug1": _reading(level, k),
                "ia": MODEL.ia(float(ua), level, SCREEN_V),
                "ig2": MODEL.ig2(float(ua), level, SCREEN_V),
                "ug2": SCREEN_V, "series_id": 0})
    return points


# levels whose readings stand on both sides of a hundredth of a volt:
# rounded each on its own, the readings of one level are two
SPLIT_LEVELS = [round(level - 0.005, 3) for level in LEVELS]


def _split_scan() -> List[Dict]:
    return _scan(SPLIT_LEVELS)


def _point(ug1: float, sid: int = 0, **extra: float) -> Dict:
    return {"ua": 100.0, "ug1": ug1, "ia": 10.0, "series_id": sid, **extra}


def _levels(points: List[Dict]) -> List[float]:
    return sorted({p["ug1"] for p in points})


class TestGatheringReadings:

    def test_readings_of_one_level_get_one_value(self) -> None:
        snapped = snap_grid_levels(
            [_point(-7.057), _point(-7.053), _point(-7.050)])
        assert _levels(snapped) == [-7.05]

    def test_the_value_is_the_mean_of_the_readings(self) -> None:
        """Not the lowest of them and not their median: three points
        read -7.06, one read -7.02."""
        snapped = snap_grid_levels(
            [_point(-7.06), _point(-7.06), _point(-7.06), _point(-7.02)])
        assert _levels(snapped) == [-7.05]

    def test_levels_a_step_apart_stay_apart(self) -> None:
        snapped = snap_grid_levels([_point(-7.05), _point(-6.04)])
        assert _levels(snapped) == [-7.05, -6.04]

    def test_the_spread_has_two_sides(self) -> None:
        inside, outside = GRID_LEVEL_SPREAD_V - 0.01, GRID_LEVEL_SPREAD_V + 0.01
        assert len(_levels(snap_grid_levels(
            [_point(-7.0), _point(-7.0 + inside)]))) == 1
        assert len(_levels(snap_grid_levels(
            [_point(-7.0), _point(-7.0 + outside)]))) == 2

    def test_a_level_is_no_wider_than_the_spread(self) -> None:
        """Readings that follow each other closely do not chain into
        one level across a whole scan."""
        readings = [-7.0 + 0.03 * k for k in range(8)]
        snapped = snap_grid_levels([_point(u) for u in readings])
        levels = _levels(snapped)
        assert len(levels) == 4
        assert all(b - a > GRID_LEVEL_SPREAD_V
                   for a, b in zip(levels, levels[1:]))

    def test_each_series_has_its_own_levels(self) -> None:
        snapped = snap_grid_levels(
            [_point(-7.05, sid=0), _point(-7.03, sid=1)])
        assert [(p["series_id"], p["ug1"]) for p in snapped] == [
            (0, -7.05), (1, -7.03)]

    def test_the_points_handed_in_are_not_changed(self) -> None:
        points = [_point(-7.057), _point(-7.053), _point(-7.05)]
        before = [dict(p) for p in points]
        snapped = snap_grid_levels(points)
        assert points == before
        # a point that already stands on its level is returned itself
        assert snapped[2] is points[2] and snapped[0] is not points[0]
        assert snapped[0] == {**points[0], "ug1": -7.05}

    def test_twice_is_once(self) -> None:
        once = snap_grid_levels(_scan())
        twice = snap_grid_levels(once)
        assert all(a is b for a, b in zip(once, twice))

    def test_a_point_without_a_grid_reading_passes(self) -> None:
        bare = {"ua": 1.0, "ia": 2.0}
        assert snap_grid_levels([bare, _point(-7.05)])[0] is bare

    def test_a_scan_gives_back_its_setpoints(self) -> None:
        assert _levels(snap_grid_levels(_scan())) == pytest.approx(
            LEVELS, abs=0.011)
        assert len(_levels(_scan())) > 3 * len(LEVELS)


class TestOneCurveIsOneLevel:

    def test_the_engine_keeps_levels_not_readings(self) -> None:
        raw = _scan()
        engine = AmplifierEngine()
        engine.set_data(raw, is_triode=False)
        assert len(_levels(engine._all_points)) == len(LEVELS)
        assert len(engine._all_points) == len(raw)
        assert len(_levels(raw)) > 3 * len(LEVELS)      # left as it was

    @pytest.mark.parametrize("screen", [
        SCREEN_V,       # the points of one screen level
        None,           # all of them
        SCREEN_V + 99,  # a level the scan has not: all of them, said aloud
    ])
    def test_a_primitive_handed_raw_readings_groups_them_too(
            self, screen: Optional[float]) -> None:
        curves = group_curves_by_ug1(_split_scan(), screen)
        assert len(curves) == len(LEVELS)
        assert all(len(ua) == 46 for _level, ua, _ia in curves)

    def test_a_load_line_crosses_each_curve_once(self) -> None:
        line = build_stage_load_line(CIRCUIT_SE, 300.0, 5.0)
        crossings = find_intersections(
            _split_scan(), line, ug2_filter=SCREEN_V)
        drives = [p["ug1"] for p in crossings]
        assert 8 <= len(drives) <= len(LEVELS)
        assert all(b - a > 0.9 for a, b in zip(drives, drives[1:]))

    def test_the_surfaces_of_a_pair_have_one_level_per_curve(self) -> None:
        surface, _same = build_pair_surfaces(_split_scan(), None, SCREEN_V)
        assert surface.levels.size == len(LEVELS)

    def test_a_real_scan_has_no_kink_of_a_split_curve(self) -> None:
        """The curve of -7 V of the real scan is recorded as -7.057 …
        -7.050 V. Split in two, it gave the polynomial fit 30 % of
        distortion at a swing of a volt."""
        points = [dict(p, series_id=0) for p in json.loads(
            REAL_SCAN.read_text(encoding="utf-8"))["points"]]
        engine = AmplifierEngine()
        engine.set_data(points, is_triode=False)
        screen = [p for p in engine._all_points
                  if abs(p.get("ug2", 0.0) - REAL_SCREEN_V) <= 5.0]
        levels = _levels(screen)
        assert all(b - a > 0.5 for a, b in zip(levels, levels[1:]))
        for method in (HD_METHOD_CHEBYSHEV, HD_METHOD_5POINT):
            result = engine.analyze(AmpParams(
                circuit=CIRCUIT_SE_XFMR, ub=250.0, ra=5.2, ra_dc=0.07,
                ug1_bias=-7.0, hd_method=method, series_id=0,
                ug2_filter=REAL_SCREEN_V, sources=[SOURCE_MEASUREMENTS],
                pa_max=100.0, amp_steps=2, ra_steps=2))
            dist = result.per_source[SOURCE_MEASUREMENTS].dist
            assert dist is not None
            assert 0.2 < dist["thd"] < 6.0, (method, dist["thd"])


# ── the levels as read, against the model the scan was made from ──

STAGES = {
    CIRCUIT_SE: dict(ub=300.0, ra=5.0),
    CIRCUIT_SE_XFMR: dict(ub=250.0, ra=5.2, ra_dc=0.07),
    CIRCUIT_PP: dict(ub=300.0, pp_raa=8.0, pp_ra_dc=0.1),
}


@pytest.fixture(scope="module")
def engines() -> Dict[str, AmplifierEngine]:
    measured, modelled = AmplifierEngine(), AmplifierEngine()
    measured.set_data(_scan(), is_triode=False)
    modelled.set_data(_scan(), is_triode=False, series_models={1: MODEL},
                      series_model_parents={1: 0})
    return {SOURCE_MEASUREMENTS: measured, MODEL_TYPE_KOREN: modelled}


def _numbers(engines, circuit: str, source: str, method: str, bias: float,
             swing: float) -> Dict:
    result = engines[source].analyze(AmpParams(
        circuit=circuit, ug1_bias=bias, half_swing=swing, hd_method=method,
        series_id=0, ug2_filter=SCREEN_V, sources=[source], pa_max=100.0,
        amp_steps=2, ra_steps=2, **STAGES[circuit]))
    dist = (result.pp_dist if circuit == CIRCUIT_PP
            else result.per_source[source].dist)
    assert dist is not None, (circuit, source, method, bias)
    codes = {w["code"] for w in result.per_source[
        SOURCE_MEASUREMENTS if circuit == CIRCUIT_PP else source].warnings}
    assert WARN_HD_FALLBACK_5POINT not in codes
    return dist


class TestLevelsAsReadAgainstTheModel:
    """Five ordinates and the polynomial fit on the scanned curves give
    what the spectrum of the model gives — at a bias on a level and
    between two, in each transformer and resistive stage."""

    @pytest.mark.parametrize("method", [HD_METHOD_5POINT,
                                        HD_METHOD_CHEBYSHEV])
    @pytest.mark.parametrize("bias", [ON_A_LEVEL, BETWEEN_LEVELS])
    @pytest.mark.parametrize("circuit", sorted(STAGES))
    def test_distortion_and_power(self, engines, circuit: str, bias: float,
                                  method: str) -> None:
        swing = 3.5
        truth = _numbers(engines, circuit, MODEL_TYPE_KOREN, HD_METHOD_DFT,
                         bias, swing)
        got = _numbers(engines, circuit, SOURCE_MEASUREMENTS, method, bias,
                       swing)
        assert got["half_swing"] == pytest.approx(swing)
        assert got["thd"] == pytest.approx(truth["thd"], rel=0.08, abs=0.05)
        assert got["pout_mw"] == pytest.approx(truth["pout_mw"], rel=0.03)

    def test_the_stages_are_worth_comparing(self, engines) -> None:
        for circuit in STAGES:
            truth = _numbers(engines, circuit, MODEL_TYPE_KOREN,
                             HD_METHOD_DFT, ON_A_LEVEL, 3.5)
            assert truth["thd"] > 0.5 and truth["pout_mw"] > 500.0


# ── five ordinates at an unset swing ──

def _crossings(levels: List[float], current) -> List[Dict]:
    """Crossings of a stage whose anode falls 10 V per mA."""
    return [{"ug1": u, "ia": current(u), "ua": 300.0 - 10.0 * current(u)}
            for u in levels]


def _linear(u: float) -> float:
    return 60.0 + 5.0 * u


class TestFiveOrdinatesAtAnUnsetSwing:

    def test_three_levels_of_a_straight_line_read_no_third_harmonic(
            self) -> None:
        """Bias and swing ends on three levels with none between: the
        second harmonic is read (zero for a straight line), the third is
        not — the ordinates at half the swing lie on the chords."""
        dist = compute_distortion(
            _crossings([-8.0, -7.0, -6.0], _linear), ug1_bias=-7.0)
        assert dist is not None
        assert dist["half_swing"] == pytest.approx(1.0)
        assert dist["hd2"] == pytest.approx(0.0, abs=1e-9)
        assert dist["hd3"] is None
        assert dist[KEY_HD3_NOT_READ] is True

    def test_the_half_swing_ordinates_are_read_between_levels(self) -> None:
        """The ordinates at half the swing lie between the levels: taken
        from the nearest level instead they made the third harmonic of a
        straight line a share of its fundamental."""
        dist = compute_distortion(
            _crossings([-9.0, -8.0, -7.0, -6.0, -5.0], _linear),
            ug1_bias=-7.0, half_swing=1.5)
        assert dist is not None
        assert dist[KEY_HD3_NOT_READ] is False
        assert dist["hd2"] == pytest.approx(0.0, abs=1e-9)
        assert dist["hd3"] == pytest.approx(0.0, abs=1e-9)

    def test_the_bias_is_the_bias_not_the_level_next_to_it(self) -> None:
        pts = _crossings([-9.0, -8.0, -7.0, -6.0, -5.0], _linear)
        dist = compute_distortion(pts, ug1_bias=-7.4)
        assert dist["ug1_0"] == pytest.approx(-7.4)
        assert dist["ia_0"] == pytest.approx(_linear(-7.4))
        # the widest symmetric swing the levels leave around it
        assert dist["half_swing"] == pytest.approx(1.6)
        assert dist["i_max"] == pytest.approx(_linear(-5.8))
        assert dist["i_min"] == pytest.approx(_linear(-9.0))

    def test_the_swing_ends_on_the_nearer_end_of_the_levels(self) -> None:
        pts = _crossings([-9.0, -8.0, -7.0, -6.0, -5.0], _linear)
        dist = compute_distortion(pts, ug1_bias=-6.2)
        assert dist["half_swing"] == pytest.approx(1.2)
        assert dist["i_max"] == pytest.approx(_linear(-5.0))

    def test_it_says_whether_it_read_between_levels(self) -> None:
        pts = _crossings([-9.0, -8.0, -7.0, -6.0, -5.0], _linear)
        assert compute_distortion(pts, ug1_bias=-7.0)["interpolated"] is False
        assert compute_distortion(pts, ug1_bias=-7.4)["interpolated"] is True
        # ordinates at half the swing between the levels are a reading too
        assert compute_distortion(
            _crossings([-8.0, -7.0, -6.0], _linear),
            ug1_bias=-7.0)["interpolated"] is True

    def test_the_diagnostics_sample_the_same_ordinates(self) -> None:
        def curved(u: float) -> float:
            return 60.0 + 5.0 * u + 0.2 * u * u

        pts = _crossings([-9.0, -8.0, -7.0, -6.0, -5.0], curved)
        for bias in (-7.0, -7.4):
            dist = compute_distortion(pts, ug1_bias=bias)
            probe = window_b1_probe(pts, ug1_bias=bias)
            assert probe["i_min"] == pytest.approx(dist["i_min"])
            assert probe["i_max"] == pytest.approx(dist["i_max"])
            # the fundamental of the five ordinates the method reports
            fundamental = (
                (dist["pt_pos"]["ia"] - dist["pt_neg"]["ia"])
                + (dist["pt_high_half"]["ia"] - dist["pt_low_half"]["ia"])
            ) / 3.0
            assert probe["b1"] == pytest.approx(fundamental)


# ── the rest point of a transformer stage between two levels ──

def _flat_curves(currents: Dict[float, float]) -> List[Dict]:
    """Curves whose current does not depend on the anode voltage."""
    return [{"ua": float(ua), "ug1": level, "ia": ia}
            for level, ia in currents.items() for ua in range(0, 401, 50)]


class TestTheRestPointBetweenTwoLevels:

    CURVES = {-9.0: 20.0, -8.0: 30.0, -7.0: 44.0}
    UB = 250.0

    def _rest(self, points: List[Dict], ra_dc: float, bias: float) -> Tuple[float, float]:
        return data_rest_point(points, TransformerLoadLine(ub=self.UB, ra_ac=5.0, ra_dc=ra_dc), bias)

    @pytest.mark.parametrize("ra_dc", [0.0, 0.5])
    def test_it_is_read_off_both_curves(self, ra_dc: float) -> None:
        ua, ia = self._rest(_flat_curves(self.CURVES), ra_dc, -7.4)
        expected = 30.0 + 0.6 * (44.0 - 30.0)
        assert ia == pytest.approx(expected)
        assert ua == pytest.approx(self.UB - ra_dc * expected)
        # not the curve of the nearer level
        assert abs(ia - 44.0) > 5.0

    @pytest.mark.parametrize("ra_dc", [0.0, 0.5])
    def test_on_a_level_it_is_that_curve(self, ra_dc: float) -> None:
        for level, current in self.CURVES.items():
            ua, ia = self._rest(_flat_curves(self.CURVES), ra_dc, level)
            assert ia == pytest.approx(current)
            assert ua == pytest.approx(self.UB - ra_dc * current)

    def test_outside_the_levels_the_nearest_is_all_there_is(self) -> None:
        curves = _flat_curves(self.CURVES)
        assert self._rest(curves, 0.0, -6.0)[1] == pytest.approx(44.0)
        assert self._rest(curves, 0.0, -11.0)[1] == pytest.approx(20.0)

    def test_a_level_too_short_to_cross_leaves_the_nearest(self) -> None:
        """One of the two enclosing levels has a single reading: there
        is nothing to cross it with, and the other answers alone."""
        curves = [p for p in _flat_curves(self.CURVES)
                  if p["ug1"] != -8.0 or p["ua"] == 0.0]
        assert self._rest(curves, 0.0, -7.4)[1] == pytest.approx(44.0)


# ── the levels of a scan, for whatever takes them from its points ──

# levels no scan here has: whoever hands them on took them from the helper
MARKED_LEVELS = [-12.5 + k for k in range(10)]

SE_LINE = build_stage_load_line(CIRCUIT_SE, 300.0, 5.0)


SWEEPS = {
    "amplitude": lambda scan: sweeps_module.sweep_amplitude(
        scan, SE_LINE, -7.0, ug2_filter=SCREEN_V, steps=3, model=MODEL,
        model_ug2=SCREEN_V),
    "load": lambda scan: sweeps_module.sweep_ra(
        scan, 300.0, 3.0, 8.0, ug1_bias=-7.0, half_swing=3.0,
        ug2_filter=SCREEN_V, steps=2, model=MODEL, model_ug2=SCREEN_V),
}


class TestTheLevelsOfAScan:
    """Whatever takes the levels of a scan straight from its points
    takes them gathered — from one helper."""

    def test_each_level_is_named_once(self) -> None:
        scan = _split_scan()
        # rounded each on its own, the readings of a level are two
        assert len({round(p["ug1"], 2) for p in scan}) == 2 * len(LEVELS)
        levels = grid_levels(scan)
        assert len(levels) == len(LEVELS)
        assert levels == pytest.approx(SPLIT_LEVELS, abs=0.006)
        assert levels == sorted(levels)

    def test_a_point_without_a_grid_reading_is_passed_over(self) -> None:
        assert grid_levels(
            [{"ua": 1.0, "ia": 2.0}, _point(-7.05), _point(-9.0)]) == [
                -9.0, -7.05]
        assert grid_levels([]) == []

    def test_gathered_points_come_back_as_the_list_handed_in(self) -> None:
        once = snap_grid_levels(_scan())
        assert snap_grid_levels(once) is once
        # one reading off its level, and the list is a new one
        more = once + [_point(ON_A_LEVEL + 0.003)]
        again = snap_grid_levels(more)
        assert again is not more
        assert _levels(again) == _levels(once)

    @pytest.mark.parametrize("name", sorted(SWEEPS))
    def test_the_sweeps_hand_on_the_gathered_levels(
            self, monkeypatch, name: str) -> None:
        handed: List[List[float]] = []
        real = sweeps_module.find_stage_intersections

        def spy(model, line, levels, **kwargs):
            handed.append(list(levels))
            return real(model, line, levels, **kwargs)

        monkeypatch.setattr(sweeps_module, "find_stage_intersections", spy)
        SWEEPS[name](_split_scan())
        assert handed
        assert all(len(levels) == len(LEVELS) for levels in handed), handed[0]

    @pytest.mark.parametrize("name", sorted(SWEEPS))
    def test_the_sweeps_take_them_from_the_helper(
            self, monkeypatch, name: str) -> None:
        handed: List[List[float]] = []
        real = sweeps_module.find_stage_intersections

        def spy(model, line, levels, **kwargs):
            handed.append(list(levels))
            return real(model, line, levels, **kwargs)

        monkeypatch.setattr(sweeps_module, "find_stage_intersections", spy)
        monkeypatch.setattr(
            sweeps_module, "grid_levels", lambda points: list(MARKED_LEVELS))
        SWEEPS[name](_scan())
        assert handed and all(levels == MARKED_LEVELS for levels in handed)

    def test_the_engine_takes_them_from_the_helper(self, monkeypatch) -> None:
        handed: List[List[float]] = []
        real = amp_stage.find_stage_intersections

        def spy(model, line, levels, **kwargs):
            handed.append(list(levels))
            return real(model, line, levels, **kwargs)

        monkeypatch.setattr(amp_stage, "find_stage_intersections", spy)
        monkeypatch.setattr(
            amp_stage, "grid_levels", lambda points: list(MARKED_LEVELS))
        engine = AmplifierEngine()
        engine.set_data(_scan(), is_triode=False, series_models={1: MODEL},
                        series_model_parents={1: 0})
        stage = engine._stage(
            MODEL_TYPE_KOREN,
            AmpParams(circuit=CIRCUIT_SE, ub=300.0, ra=5.0, ug1_bias=-7.0,
                      ug2_filter=SCREEN_V), _scan(), SE_LINE)
        assert stage.model is not None and stage.crossings
        assert handed == [MARKED_LEVELS]

    def test_the_slopes_of_the_tube_are_read_off_whole_curves(self) -> None:
        """Transconductance and internal resistance from the scan: the
        readings of a level are one curve there as well."""
        scan = _split_scan()
        crossings = find_intersections(scan, SE_LINE, ug2_filter=SCREEN_V)
        raw = _numerical_gm_ra(scan, crossings, -7.0)
        gathered = _numerical_gm_ra(snap_grid_levels(scan), crossings, -7.0)
        assert raw is not None and raw == gathered
        # ... which is what the model the scan was made from has
        rest = interp_intersection(crossings, -7.0)
        truth = model_gm_ra(MODEL, rest["ua"], -7.0, SCREEN_V)
        assert raw["gm"] == pytest.approx(truth["gm"], rel=0.05)
