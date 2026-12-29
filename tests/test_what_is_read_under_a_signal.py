"""What the panel tells of a stage under a signal that lasts is read where the
signal has put it, of each of its tubes.

A signal moves the mean current, and with it the line of a stage behind a winding
or a capacitor. The voltages at the ends of the swing, the current of a screen held
by a capacitor and the distortion with feedback around the stage are those of the
line it moves to; the screen and the anode of the second tube of a pair are read
along its own cycle. Each is held here against the same circuit followed in time,
with laws of tubes the program knows nothing of.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pytest

from lm19.amp_engine import AmplifierEngine, AmpParams, SourceResult
from lm19.amplifier.constants import (
    CIRCUIT_CF, CIRCUIT_PP, CIRCUIT_SE_XFMR, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT, LIMIT_DATA, LIMIT_GRID_CURRENT,
)
from lm19.amplifier.distortion import KEY_IQ_TUBE_B, KEY_PA_AVG_TUBE_B
from lm19.constants import MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS, TOPOLOGY_PENTODE, TOPOLOGY_TRIODE

SAMPLES = 256
CYCLE = np.cos(2.0 * np.pi * (np.arange(SAMPLES) + 0.5) / SAMPLES)


@dataclass(frozen=True)
class Law:
    """A tube as a fitted model of a series: the law of three halves, and of a
    pentode (``mu_screen``) a screen that takes the more the lower its anode."""
    mu: float
    k_ma: float
    mu_screen: float = 0.0
    model_type: str = MODEL_TYPE_KOREN
    name: str = "law"
    pa_max: float = 12.0
    uh: float = 6.3
    ih: float = 0.76

    @property
    def topology(self) -> str:
        return TOPOLOGY_PENTODE if self.mu_screen else TOPOLOGY_TRIODE

    def _both(self, ua: Any, ug1: Any, ug2: Any) -> Tuple[Any, Any]:
        ua = np.maximum(np.asarray(ua, float), 0.0)
        drive = np.asarray(ug1, float) + ua / self.mu
        if self.mu_screen:
            drive = drive + np.asarray(ug2, float) / self.mu_screen
        cathode = self.k_ma * np.maximum(drive, 0.0) ** 1.5
        share = 0.88 * (1.0 - np.exp(-ua / 25.0)) if self.mu_screen else np.ones_like(cathode)
        return cathode * share, cathode * (1.0 - share)

    def ia_array(self, ua: Any, ug1: Any, ug2: Any = 0.0) -> np.ndarray:
        return self._both(ua, ug1, ug2)[0]

    def ig2_array(self, ua: Any, ug1: Any, ug2: Any = 0.0) -> np.ndarray:
        return self._both(ua, ug1, ug2)[1]

    def ia(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
        return float(self._both(ua, ug1, ug2)[0])

    def ig2(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
        return float(self._both(ua, ug1, ug2)[1])

    def params_dict(self) -> Dict[str, float]:
        return {"mu": self.mu, "k_ma": self.k_ma}

    def generate_scan(self, grid: Any) -> List[Dict]:
        return []

    def scan(self, series: int, top: float, deepest: float, step: float, ug2: float = 0.0) -> List[Dict]:
        return [{"ua": float(ua), "ug1": float(ug1), "ug2": ug2, "ia": self.ia(ua, ug1, ug2),
                 "ig2": self.ig2(ua, ug1, ug2), "series_id": series}
                for ug1 in np.arange(deepest, step / 2.0, step) for ua in np.arange(0.0, top + 1.0, 10.0)]


TRIODE, OTHER_TRIODE = Law(17.0, 0.6), Law(15.0, 0.6)
PENTODE, OTHER_PENTODE = Law(900.0, 3.2, 19.0), Law(900.0, 3.2, 17.5)


def _root(rising: Callable[[Any], Any], low: Any, high: Any) -> Any:
    low, high = np.array(low, float), np.array(high, float)
    for _ in range(60):
        middle = (low + high) / 2.0
        above = np.asarray(rising(middle)) > 0.0
        low, high = np.where(above, low, middle), np.where(above, middle, high)
    return (low + high) / 2.0


def _with_none_left(across: Callable[[float], np.ndarray], low: float, high: float) -> np.ndarray:
    """The wave ``across(at)`` for the ``at`` that leaves its mean at zero; the
    mean falls as ``at`` rises."""
    return across(float(_root(lambda at: -float(across(float(at)).mean()), low, high)))


def _analysed(params: AmpParams, *series: List[Dict], model: Any = None) -> SourceResult:
    engine = AmplifierEngine()
    engine.set_data([point for one in series for point in one],
                    series_models={9: model} if model is not None else {},
                    series_model_parents={9: 1} if model is not None else {})
    result = engine.analyze(params)
    assert not result.error, result.error
    source = result.per_source[MODEL_TYPE_KOREN if model is not None else SOURCE_MEASUREMENTS]
    if result.pp_dist is not None:
        source.dist = result.pp_dist
    assert source.dist is not None, source.dist_error or result.pp_dist_error
    return source


# ── the ends of the swing ─────────────────────────────────────────────

@pytest.mark.parametrize("rk, rl, bias, swing", [(10.0, 5.0, -6.0, 40.0), (22.0, 5.0, -6.0, 30.0)])
def test_the_output_of_a_follower_at_the_ends_of_its_swing(rk: float, rl: float, bias: float, swing: float) -> None:
    """Its capacitor takes the mean of the output, and that is not the voltage
    at rest: at the negative end the cathode was told six volts too low."""
    ub = 250.0
    at_rest = float(_root(lambda uk: uk / rk - TRIODE.ia(ub - uk, bias), 0.0, ub))

    def cathode(over_the_capacitor: float) -> np.ndarray:
        return _root(lambda uk: uk / rk + (uk - over_the_capacitor) / rl - TRIODE.ia_array(
            ub - uk, bias + at_rest + swing * CYCLE - uk), np.zeros(SAMPLES), np.full(SAMPLES, ub))

    held = float(_root(lambda uc: uc - float(cathode(float(uc)).mean()), 0.0, ub))
    ends = _root(lambda uk: uk / rk + (uk - held) / rl - TRIODE.ia_array(
        ub - uk, bias + at_rest + swing * np.array([-1.0, 1.0]) - uk), np.zeros(2), np.full(2, ub))
    told = _analysed(AmpParams(
        circuit=CIRCUIT_CF, ub=ub, cf_rk=rk, cf_rl=rl, ug1_bias=bias, half_swing=swing, series_id=1,
        hd_method=HD_METHOD_DFT, sources=[MODEL_TYPE_KOREN]),
        TRIODE.scan(1, 400.0, -30.0, 1.0), model=TRIODE).follower
    assert abs(held - at_rest) > 2.0        # (else there is nothing to tell apart)
    assert told["cathode_rest_v"] == pytest.approx(at_rest, abs=0.1)
    assert (told["out_neg_v"], told["out_pos_v"]) == pytest.approx(tuple(ends), abs=0.3)


# ── the screen ────────────────────────────────────────────────────────

SCREEN_V = 250.0


def _on_a_winding(tube: Law, ub: float, ra: float, ra_dc: float, bias: float, swing: float,
                  screen: float) -> np.ndarray:
    """The anode of a single tube behind a transformer over a cycle."""
    grid = bias + swing * CYCLE

    def anode(mean_ma: float) -> np.ndarray:
        behind_it = ub - ra_dc * mean_ma
        return _root(lambda ua: tube.ia_array(ua, grid, screen) - mean_ma - (behind_it - ua) / ra,
                     np.zeros(SAMPLES), np.full(SAMPLES, 4.0 * ub + ra * 100.0))

    mean = float(_root(lambda ma: ma - float(tube.ia_array(anode(float(ma)), grid, screen).mean()), 0.0, 200.0))
    return anode(mean)


@pytest.mark.parametrize("ra, bias, swing", [(9.0, -7.0, 6.9), (16.0, -7.0, 6.5)])
def test_the_mean_current_of_a_screen_held_by_its_capacitor(ra: float, bias: float, swing: float) -> None:
    ub, ra_dc, resistor = 250.0, 0.2, 3.3
    source = _analysed(AmpParams(
        circuit=CIRCUIT_SE_XFMR, ub=ub, ra=ra, ra_dc=ra_dc, ug1_bias=bias, half_swing=swing, series_id=1,
        ug2_filter=SCREEN_V, screen_supply=SCREEN_V, screen_resistor=resistor, screen_bypass=True,
        hd_method=HD_METHOD_DFT, sources=[MODEL_TYPE_KOREN]),
        PENTODE.scan(1, 600.0, -20.0, 1.0, SCREEN_V), model=PENTODE)
    feed = source.screen_feed
    anode = _on_a_winding(PENTODE, ub, ra, ra_dc, bias, swing, feed["screen_rest_v"])
    along = PENTODE.ig2_array(anode, bias + swing * CYCLE, feed["screen_rest_v"])
    assert feed["ig2_mean_ma"] == pytest.approx(float(along.mean()), rel=0.01)


def test_what_a_screen_takes_at_rest_is_the_current_of_its_tube() -> None:
    """The cathode resistor of a self-biased stage is told by it."""
    ub, bias = 250.0, -7.0
    source = _analysed(AmpParams(
        circuit=CIRCUIT_SE_XFMR, ub=ub, ra=5.0, ra_dc=0.2, ug1_bias=bias, half_swing=5.0, series_id=1,
        ug2_filter=SCREEN_V, hd_method=HD_METHOD_CHEBYSHEV, sources=[SOURCE_MEASUREMENTS]),
        PENTODE.scan(1, 600.0, -20.0, 1.0, SCREEN_V))
    at_rest = float(_root(lambda ua: PENTODE.ia(ua, bias, SCREEN_V) - (ub - ua) / 0.2, 0.0, ub))
    assert source.dist["ua_0"] == pytest.approx(at_rest, abs=0.2)
    assert source.ig2_rest_ma == pytest.approx(PENTODE.ig2(at_rest, bias, SCREEN_V), rel=0.01)
    assert source.ig2_rest_ma > 1.0


# ── the two tubes of a pair ───────────────────────────────────────────

def _of_a_pair(a: Law, b: Law, bias: float, swing: float, raa: float, screen: float = 0.0,
               **more: Any) -> AmpParams:
    del a, b
    asked: Dict[str, Any] = dict(
        circuit=CIRCUIT_PP, ub=250.0, ug1_bias=bias, half_swing=swing, pp_raa=raa, pp_ra_dc=0.1, series_id=1,
        ug2_filter=screen or None, pp_matched=False, pp_tube_b_sid=2, hd_method=HD_METHOD_CHEBYSHEV,
        sources=[SOURCE_MEASUREMENTS])
    return AmpParams(**{**asked, **more})


def _pair_in_time(a: Law, b: Law, bias: float, swing: float, raa: float, screen: float = 0.0
                  ) -> Dict[str, Tuple[float, float]]:
    """W, of tube A and of tube B: what the anode and the screen take."""
    ub, ra_dc, load = 250.0, 0.1, raa / 4.0
    rest = [float(_root(lambda ua: tube.ia(ua, bias, screen) - (ub - ua) / ra_dc, 0.0, ub)) for tube in (a, b)]
    grids = bias + swing * CYCLE, bias - swing * CYCLE

    def winding(direct_ma: float) -> np.ndarray:
        return _root(lambda v: v / load + direct_ma - a.ia_array(rest[0] - v, grids[0], screen)
                     + b.ia_array(rest[1] + v, grids[1], screen),
                     np.full(SAMPLES, -rest[1]), np.full(SAMPLES, rest[0]))

    v = _with_none_left(winding, -80.0, 80.0)
    anodes = rest[0] - v, rest[1] + v
    return {"anode": tuple(float((ua * tube.ia_array(ua, grid, screen)).mean()) / 1000.0
                           for tube, ua, grid in zip((a, b), anodes, grids)),
            "screen": tuple(screen * float(tube.ig2_array(ua, grid, screen).mean()) / 1000.0
                            for tube, ua, grid in zip((a, b), anodes, grids))}


def test_each_screen_of_a_pair_is_read_along_the_cycle_of_its_own_tube() -> None:
    bias, swing, raa = -10.0, 9.0, 8.0
    scans = PENTODE.scan(1, 500.0, -24.0, 1.0, SCREEN_V), OTHER_PENTODE.scan(2, 500.0, -24.0, 1.0, SCREEN_V)
    source = _analysed(_of_a_pair(PENTODE, OTHER_PENTODE, bias, swing, raa, SCREEN_V), *scans)
    of_a, of_b = _pair_in_time(PENTODE, OTHER_PENTODE, bias, swing, raa, SCREEN_V)["screen"]
    assert source.pg2_signal_mw / 1000.0 == pytest.approx(of_a, rel=0.01)
    assert source.pg2_b_signal_mw / 1000.0 == pytest.approx(of_b, rel=0.01)
    turned = _analysed(_of_a_pair(OTHER_PENTODE, PENTODE, bias, swing, raa, SCREEN_V, series_id=2, pp_tube_b_sid=1),
                       *scans)
    assert (turned.pg2_signal_mw, turned.pg2_b_signal_mw) == pytest.approx(
        (source.pg2_b_signal_mw, source.pg2_signal_mw), rel=1e-3)


def test_auto_q_holds_the_second_tube_to_its_card_under_the_signal() -> None:
    """In class AB a tube is hotter at work than at rest: by its rest alone the
    bias found for a pair would have burnt the second one."""
    swing, raa = 13.0, 6.0
    engine = AmplifierEngine()
    engine.set_data(TRIODE.scan(1, 560.0, -40.0, 1.0) + OTHER_TRIODE.scan(2, 560.0, -40.0, 1.0), is_triode=True)

    def found(card_of_b_w: float) -> Dict:
        return engine.bias_of_least_distortion(_of_a_pair(
            TRIODE, OTHER_TRIODE, -14.0, swing, raa, pa_max=100.0, pa_max_b=card_of_b_w))

    free = found(100.0)
    at_work = _pair_in_time(TRIODE, OTHER_TRIODE, free["ug1"], swing, raa)["anode"][1]
    card_w = 0.8 * at_work
    held = found(card_w)
    assert held is not None and held["ug1"] < free["ug1"]
    assert _pair_in_time(TRIODE, OTHER_TRIODE, held["ug1"], swing, raa)["anode"][1] <= 1.02 * card_w
    # (it is the signal that says so: at rest the tube has room to spare there)
    dist = _analysed(_of_a_pair(TRIODE, OTHER_TRIODE, held["ug1"], swing, raa),
                     TRIODE.scan(1, 560.0, -40.0, 1.0), OTHER_TRIODE.scan(2, 560.0, -40.0, 1.0)).dist
    assert dist[KEY_IQ_TUBE_B] * 250.0 / 1000.0 < 0.9 * dist[KEY_PA_AVG_TUBE_B] / 1000.0


# ── feedback around the stage ─────────────────────────────────────────

@pytest.mark.parametrize("ra, bias, swing, db", [(10.0, -8.0, 7.9, 12.0), (30.0, -10.0, 9.0, 20.0)])
def test_the_distortion_with_feedback_has_the_mean_current_of_the_loop(ra: float, bias: float, swing: float,
                                                                       db: float) -> None:
    """The loop takes most of the second harmonic off, and with it most of
    what the signal had moved the mean by."""
    ub, ra_dc = 250.0, 0.2
    source = _analysed(AmpParams(
        circuit=CIRCUIT_SE_XFMR, ub=ub, ra=ra, ra_dc=ra_dc, ug1_bias=bias, half_swing=swing, series_id=1,
        nfb_db=db, hd_method=HD_METHOD_CHEBYSHEV, sources=[SOURCE_MEASUREMENTS]), TRIODE.scan(1, 700.0, -21.0, 0.5))
    assert source.nfb_loop is not None, source.nfb_loop_error
    at_rest = float(_root(lambda ua: TRIODE.ia(ua, bias) - (ub - ua) / ra_dc, 0.0, ub))
    s = (TRIODE.ia(at_rest, bias + 0.01) - TRIODE.ia(at_rest, bias - 0.01)) / 0.02
    ri = 0.2 / (TRIODE.ia(at_rest + 0.1, bias) - TRIODE.ia(at_rest - 0.1, bias))
    back = (10.0 ** (db / 20.0) - 1.0) / (s * ri * ra / (ri + ra))

    def thd(drive: float) -> float:
        def anode(mean_ma: float) -> np.ndarray:
            behind_it = ub - ra_dc * mean_ma
            return _root(lambda ua: TRIODE.ia_array(ua, bias + drive * CYCLE + back * (ua - at_rest))
                         - mean_ma - (behind_it - ua) / ra, np.zeros(SAMPLES), np.full(SAMPLES, 6.0 * ub))

        mean = float(_root(lambda ma: ma - float(((ub - ra_dc * ma - anode(float(ma))) / ra + ma).mean()), 0.0, 200.0))
        lines = np.abs(np.fft.rfft(anode(mean)))
        return 100.0 * float(np.sqrt((lines[2:10] ** 2).sum()) / lines[1])

    assert source.nfb_loop["thd"] == pytest.approx(thd(source.nfb_loop["drive"]), rel=0.006)


# ── small ones ────────────────────────────────────────────────────────

def test_the_screen_at_rest_beside_a_cathode_winding() -> None:
    """The direct drop on the winding of the anode stands on that of the
    cathode too, and the grid rests below the bias by it."""
    ub, bias, ra_dc, gamma = 250.0, -7.0, 0.6, 0.1
    source = _analysed(AmpParams(
        circuit=CIRCUIT_SE_XFMR, ub=ub, ra=5.0, ra_dc=ra_dc, ug1_bias=bias, half_swing=5.0, series_id=1,
        ug2_filter=SCREEN_V, cathode_winding=gamma, hd_method=HD_METHOD_DFT, sources=[MODEL_TYPE_KOREN]),
        PENTODE.scan(1, 600.0, -20.0, 1.0, SCREEN_V), model=PENTODE)
    ua = source.dist["ua_0"]
    share = gamma / (1.0 + gamma)
    grid, screen = bias + share * (ua - ub), SCREEN_V + share * (ua - ub)
    assert bias - grid > 1.0            # (else there is nothing to tell apart)
    assert source.dist["ia_0"] == pytest.approx(PENTODE.ia(ua, grid, screen), rel=0.01)
    ig2 = PENTODE.ig2(ua, grid, screen)
    assert source.ig2_rest_ma == pytest.approx(ig2, rel=0.08)
    assert source.pg2_mw == pytest.approx(ig2 * screen, rel=0.08)


@pytest.mark.parametrize("deepest_shown, limit", [(0.0, LIMIT_GRID_CURRENT), (-2.0, LIMIT_DATA)])
def test_a_pair_is_told_no_smaller_limit_than_the_swing_it_is_read_at(deepest_shown: float, limit: str) -> None:
    """The line of one tube meets no curve past the end of its scan; the pair,
    solved together, goes on to the highest level."""
    points = [p for p in TRIODE.scan(1, 260.0, -24.0, 1.0) if p["ug1"] <= deepest_shown]
    points = [p for p in points if p["ug1"] < -5.0 or p["ua"] <= 90.0]      # (the hot curves cut short)
    source = _analysed(AmpParams(
        circuit=CIRCUIT_PP, ub=250.0, ug1_bias=-10.0, pp_raa=20.0, pp_ra_dc=0.1, series_id=1,
        hd_method=HD_METHOD_CHEBYSHEV, sources=[SOURCE_MEASUREMENTS]), points)
    assert source.dist["half_swing"] == pytest.approx(10.0 + deepest_shown, abs=0.1)
    assert source.headroom["swing_pos"] == pytest.approx(source.dist["half_swing"], abs=0.05)
    assert source.headroom["clip_pos"] == limit
