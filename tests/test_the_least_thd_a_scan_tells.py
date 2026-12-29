"""What an optimizer says of the stage it offers, where a scan does not tell it.

A pair has little distortion, and of thousands of stages read off measured curves the
best is one whose errors of the readings had happened to cancel: THD 0.0006 %, where a
second scan of the same tube would have said 0.1 to 0.7. Set to that stage, the panel
said that its swing held four curves and the figure was approximate; the optimizer had
not said a word.

The choice itself is by what was read: ranked by what the readings tell apart, the run
went for the stages with the most signal, and those have more distortion.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pytest

import lm19.optimizer_refine as refine
from app.amplifier_report import optimizer_warning_texts
from app.optimize_worker import OptimizeWorker
from i18n_setup import t
from lm19.amplifier import PushPullLoadLine
from lm19.amplifier.constants import (
    CIRCUIT_PP, CIRCUIT_SE, HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT, KEY_FEW_LEVELS, OPT_TARGET_MIN_THD,
)
from lm19.amplifier.curve_slopes import scan_read_once_more
from lm19.amplifier.pair_on_curves import compute_distortion_chebyshev_pp, pp_distortion
from lm19.amplifier.stage_params import StageCoupling
from lm19.analysis import noise_of_a_current
from lm19.optimizer import OptimizerConstraints, OptimizerResult, OptPoint, optimize_pp
from lm19.optimizer_point import PairOfTubes, StageSetting
from lm19.optimizer_refine import thd_not_told
from tests.test_a_pair_is_swept_by_the_method_of_the_panel import BIAS, RAA, SCREEN_V, SWING, UB, scan
from tests.test_what_is_read_under_a_signal import OTHER_PENTODE, PENTODE, Law

# The anode of these scans is read so often, V.
_EVERY_V = 50.0


def _constraints(method: str = HD_METHOD_CHEBYSHEV, **asked: Any) -> OptimizerConstraints:
    return OptimizerConstraints(**{**dict(circuit=CIRCUIT_PP, hd_method=method, pa_max_w=100.0, pp_ra_dc=0.0), **asked})


def _scanned(tube: Law, dice: Optional[np.random.Generator] = None, step: float = 1.0) -> List[Dict]:
    """The curves of a tube; with ``dice`` - as the tester reads them."""
    points = [p for p in tube.scan(0, 400.0, -14.0, step, SCREEN_V) if p["ua"] % _EVERY_V == 0]
    return points if dice is None else [dict(p, ia=round(p["ia"], 2)) for p in scan_read_once_more(points, dice)]


def _pair(points: List[Dict], method: str = HD_METHOD_CHEBYSHEV, model: Any = None,
          points_b: Optional[List[Dict]] = None) -> PairOfTubes:
    return PairOfTubes(points, points_b, _constraints(method), method, ug2_filter=SCREEN_V, ug2_supply=SCREEN_V, model=model)


def _setting(bias: float = BIAS, raa: float = RAA, swing: float = SWING) -> StageSetting:
    return StageSetting(UB, SCREEN_V, bias, raa, StageCoupling(), swing)


def _point(points: List[Dict], method: str = HD_METHOD_CHEBYSHEV, *, model: Any = None,
           points_b: Optional[List[Dict]] = None, **setting: float) -> OptPoint:
    return _pair(points, method, model, points_b).point(_setting(**setting))


# ── how sure the figure is ──

# The stages of a small search: a bias, a load, a swing.
STAGES = [_setting(bias, raa, swing)
          for bias in (-9.0, -8.0, -7.0, -6.0) for raa in (4.0, 8.0, 12.0) for swing in (2.0, 3.0)]


@pytest.fixture(scope="module")
def offered() -> List[Dict[str, float]]:
    """Of seven scans of one tube the stage with the least THD: as it was read, as it is
    told, and as the tube has it."""
    exact, found = _pair(_scanned(PENTODE, step=0.5)), []
    for seed in range(7):
        points = _scanned(PENTODE, np.random.default_rng(seed))
        pair = _pair(points)
        stage = min(STAGES, key=lambda one: pair.point(one).thd)
        found.append({"read": pair.point(stage).thd, "true": exact.point(stage).thd,
                      "told": thd_not_told(pair.point(stage), points, _constraints(), SCREEN_V)})
    return found


def test_the_least_that_is_read_is_less_than_the_tube_has(offered: List[Dict[str, float]]) -> None:
    assert np.median([one["true"] / one["read"] for one in offered]) > 1.5


def test_what_is_told_is_about_as_much_as_it_has(offered: List[Dict[str, float]]) -> None:
    """(the errors of a scan are guessed, and told to be rather too large)"""
    told = [one["told"] / one["true"] for one in offered if one["told"] is not None]
    assert len(told) >= 5 and sum(one > 1.0 for one in told) >= len(told) - 1 and np.median(told) < 10.0, offered


def test_a_stage_that_distorts_is_told_well() -> None:
    """Its harmonics stand far over the errors of the readings."""
    points = _scanned(PENTODE, np.random.default_rng(1))
    point = _point(points, raa=30.0, bias=-8.0, swing=6.0)
    assert point.thd > 5.0 and thd_not_told(point, points, _constraints(), SCREEN_V) is None


def test_neither_a_stage_on_a_model_nor_one_tube_is_read_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first has no readings; the second harmonic of the other stands far over
    their errors."""
    on_a_model = _point(PENTODE.scan(0, 500.0, -24.0, 1.0, SCREEN_V), HD_METHOD_DFT, model=PENTODE)
    assert on_a_model.on_model and on_a_model.few_levels is None
    monkeypatch.setattr(refine, "scan_read_once_more", lambda *_of: pytest.fail("read again"))
    assert thd_not_told(on_a_model, _scanned(PENTODE), _constraints(HD_METHOD_DFT), SCREEN_V) is None
    assert thd_not_told(_point(_scanned(PENTODE)), _scanned(PENTODE), _constraints(circuit=CIRCUIT_SE), SCREEN_V) is None


def test_it_is_the_same_at_every_asking_and_a_cancel_ends_it(monkeypatch: pytest.MonkeyPatch) -> None:
    point = _point(scan(), HD_METHOD_5POINT)
    told = [thd_not_told(point, scan(), _constraints(HD_METHOD_5POINT), SCREEN_V) for _ in range(2)]
    assert told[0] == told[1] > 0.05
    read, asked = [], iter([False, False, False, True])
    monkeypatch.setattr(refine, "scan_read_once_more", lambda points, noise: read.append(1) or points)
    assert thd_not_told(point, scan(), _constraints(HD_METHOD_5POINT), SCREEN_V, cancelled=lambda: next(asked)) is None
    assert len(read) == 3


@pytest.mark.parametrize("two_tubes", [False, True], ids=["a pair of one tube", "two tubes"])
def test_every_tube_of_the_pair_is_read_again_whatever_the_method(monkeypatch: pytest.MonkeyPatch, two_tubes: bool) -> None:
    first, second = scan(), _scanned(OTHER_PENTODE) if two_tubes else None
    real, read = refine.scan_read_once_more, []
    monkeypatch.setattr(refine, "scan_read_once_more", lambda points, noise: read.append(points) or real(points, noise))
    # (what comes out, however near the figure it is)
    monkeypatch.setattr(refine, "_TOLD_WITHIN", 0.0)
    told = {method: thd_not_told(_point(first, method, points_b=second), first, _constraints(method), SCREEN_V, second)
            for method in (HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV)}
    assert {id(points) for points in read} == {id(first)} | ({id(second)} if two_tubes else set())
    assert told[HD_METHOD_5POINT] == told[HD_METHOD_CHEBYSHEV] >= _point(first, points_b=second).thd


def test_five_ordinates_do_not_speak_for_the_harmonic_they_do_not_know() -> None:
    """They read no harmonic of this tube at that swing, and it has a fifth one of 1 %:
    their run was sure of 0.4 % at the most where the tube had six."""
    point = _point(scan(), HD_METHOD_5POINT)
    assert point.thd < 0.01
    assert 1.0 < thd_not_told(point, scan(), _constraints(HD_METHOD_5POINT), SCREEN_V) < 3.0


def test_a_scan_read_once_more_is_the_same_scan_a_little_off() -> None:
    """The readings of a level stand at one voltage, as they did."""
    points = _scanned(PENTODE)
    again = scan_read_once_more(points, np.random.default_rng(3))
    assert len(again) == len(points)
    by_level: Dict[float, set] = {}
    for p, q in zip(points, again):
        assert (q["ug2"], q["ig2"], q["series_id"]) == (p["ug2"], p["ig2"], p["series_id"])
        assert abs(q["ug1"] - p["ug1"]) < 0.15 and abs(q["ua"] - p["ua"]) < 3.0
        by_level.setdefault(p["ug1"], set()).add(q["ug1"])
    assert all(len(levels) == 1 and levels != {level} for level, levels in by_level.items()) and len(by_level) == 15
    off = np.array([(q["ia"] - p["ia"]) / noise_of_a_current(p["ia"]) for p, q in zip(points, again) if p["ia"] > 1.0])
    assert len(off) > 60 and np.std(off) == pytest.approx(1.0, abs=0.2)
    assert [p["ia"] for p in points] == [p["ia"] for p in _scanned(PENTODE)]            # (those given stay)


# ── who asks, and what is chosen ──

def test_the_run_asks_it_of_the_stage_it_offers(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: List[tuple] = []

    def told(point: OptPoint, *of: Any, cancelled: Any) -> float:
        asked.append((point, of, cancelled))
        return 0.7

    monkeypatch.setattr(refine, "thd_not_told", told)
    points, second = scan(), _scanned(OTHER_PENTODE)
    constraints = _constraints(target=OPT_TARGET_MIN_THD, pout_min_w=0.5, ug1_range=(BIAS - 1.0, BIAS + 1.0),
                               ra_range=(4.0, 10.0), ug1_steps=2, ra_steps=2, swing_steps=2)
    worker, results = OptimizeWorker(points, constraints, UB, ug2_filter=SCREEN_V, points_b=second), []
    worker.finished_ok.connect(results.append)
    worker.run()
    (result,), ((point, of, cancelled),) = results, asked
    assert point is result.refined is result.offered and result.thd_may_be == 0.7
    assert of[0] is points and of[1] is constraints and of[2] == SCREEN_V and of[3] is second
    assert not cancelled()
    worker.stop()
    assert cancelled()


def test_the_best_is_the_one_with_the_least_that_was_read() -> None:
    result = optimize_pp(scan(), UB, _constraints(
        HD_METHOD_5POINT, target=OPT_TARGET_MIN_THD, pout_min_w=0.5, ug1_range=(BIAS - 1.0, BIAS + 1.0), ra_range=(4.0, 10.0),
        ug1_steps=5, ra_steps=4), ug2_filter=SCREEN_V)
    for point in (result.best, *result.pareto_front):
        read = pp_distortion(scan(), PushPullLoadLine(UB, ra_aa=point.ra, ra_dc=0.0), point.ug1, half_swing=point.half_swing)
        assert point.thd == pytest.approx(read["thd"], rel=1e-6)
    assert result.best.thd == min(point.thd for point in result.grid_points if point.valid)


def test_a_swing_with_next_to_no_curves_in_it_says_how_many() -> None:
    line = PushPullLoadLine(UB, ra_aa=RAA, ra_dc=0.0)
    read = compute_distortion_chebyshev_pp(scan(2.0), line, BIAS, half_swing=3.0)
    assert _point(scan(2.0), swing=3.0).few_levels == read[KEY_FEW_LEVELS] == 3
    assert _point(scan()).few_levels is None


# ── in words ──

def _offered(**more: Any) -> OptPoint:
    return OptPoint(**{**dict(
        ub=250.0, ug2=200.0, ug1=-8.0, ra=8.0, thd=0.004, hd2=0.0, hd3=0.002, pout_mw=1500.0, pa_mw=5000.0, ia_0=20.0,
        ua_0=250.0, amp_class="A", max_swing=4.0, half_swing=3.0), **more})


def test_the_run_says_both_of_the_point_it_offers() -> None:
    def told(**result: Any) -> List[str]:
        return optimizer_warning_texts(OptimizerResult(**result), feedback_on=False)

    plain, few = _offered(), _offered(few_levels=3)
    assert told(best=plain) == [] == told()
    assert told(best=few) == [t("amp.opt_point_few_levels", n=3)]
    assert told(best=plain, thd_may_be=0.6789) == [t("amp.opt_point_thd_not_told", thd="0.00", most="0.68")]
    assert told(best=plain, thd_may_be=0.0432) == [t("amp.opt_point_thd_not_told", thd="0.00", most="0.043")]
    # (of the one offered: the refined one, not the point of the grid it came from)
    assert told(best=few, refined=plain) == [] and len(told(best=plain, refined=few)) == 1
