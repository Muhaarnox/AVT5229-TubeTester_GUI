"""The stages beside the plain resistive one: a pair of tubes on its composite,
a load behind a transformer, a screen that loads the cathode, real scans.

The pair is fed characteristics of a known bend, whose harmonics are closed
forms; a transformer stage is held to the same stage worked out by hand
(tests/_fixtures.py).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import pytest

from lm19.amplifier import (
    PushPullLoadLine,
    ResistiveLoadLine,
    TransformerLoadLine,
    composite_characteristic,
    compute_distortion,
    compute_imd,
    compute_stage_params,
    find_intersections,
    pp_distortion,
    sweep_amplitude,
    sweep_pp_amplitude,
    sweep_ra,
)
from lm19.amplifier.distortion import data_rest_point
from lm19.tube_sim import load_model, quick_pentode, quick_triode
from tests._fixtures import LawTriode, make_triode_points, stage_of
from tests._real_data import load_points

# ── module local constants ──
BIAS_V = -8.0
# A transformer with 200 Ohm of winding and 10 kOhm of load, and the triode
# at rest behind it: 244 V, 11 mA, the levels of its scan 3 V below.
XFMR = TransformerLoadLine(ub=250.0, ra_dc=0.2, ra_ac=10.0)
XFMR_BIAS_V = -7.0


# ═══════════════════════════════════════════════════════════════════
#  A pair on a characteristic of a known bend
# ═══════════════════════════════════════════════════════════════════

def _bent_tube(a1: float, a2: float, a3: float, half_swing: float) -> List[Dict]:
    """One reading at each grid level of Ia = 10 + a1*x + a2*x^2 + a3*x^3, x
    from the bias, the levels a quarter of the swing apart: the ordinates of
    the method stand on them."""
    points = []
    for k in range(-6, 7):
        x = k * half_swing / 4.0
        points.append({"ug1": BIAS_V + x, "ua": 200.0 - 10.0 * x,
                       "ia": 10.0 + a1 * x + a2 * x ** 2 + a3 * x ** 3})
    return points


class TestAPairOfAKnownBend:
    """Two tubes alike, driven against each other: what is even in the
    characteristic cancels, what is odd doubles."""

    LINE = PushPullLoadLine(ub=300, ra_aa=40.0)

    @pytest.mark.parametrize("a1, a2, a3, half_swing", [
        (2.0, 0.0, 0.0, 3.0), (2.0, 0.3, 0.0, 2.0), (2.0, -0.2, 0.0, 2.5),
        (2.0, 0.1, 0.02, 3.0), (3.0, 0.2, 0.03, 1.0), (2.0, 0.0, 0.05, 3.0)],
        ids=["straight", "a square", "a square the other way", "a square and a cube",
             "a small swing", "a cube"])
    def test_the_harmonics_and_the_power(self, a1: float, a2: float, a3: float,
                                         half_swing: float) -> None:
        dist = pp_distortion(_bent_tube(a1, a2, a3, half_swing), self.LINE,
                             ug1_bias=BIAS_V, half_swing=half_swing)
        # the composite is 2*a1*x + 2*a3*x^3; a sine of V has
        # B1 = 2*a1*V + 1.5*a3*V^3 and B3 = a3*V^3/2 in it
        first = 2.0 * a1 * half_swing + 1.5 * a3 * half_swing ** 3
        third = 0.5 * a3 * half_swing ** 3
        assert dist["hd2"] == pytest.approx(0.0, abs=1e-9)
        assert dist["hd3"] == pytest.approx(100.0 * third / first, rel=1e-6, abs=1e-9)
        assert dist["thd"] == pytest.approx(dist["hd3"], abs=1e-9)
        # peak to peak on a quarter of the load from anode to anode
        swing = 4.0 * (a1 * half_swing + a3 * half_swing ** 3)
        assert dist["i_max"] - dist["i_min"] == pytest.approx(swing)
        assert dist["pout_mw"] == pytest.approx(swing ** 2 * 10.0 / 8.0)


# ═══════════════════════════════════════════════════════════════════
#  The composite of a pair, and a pair of two tubes
# ═══════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("make, tube, bias, ug2", [
    (quick_triode, "12AU7", -10.0, None), (quick_pentode, "EL84", -7.5, 250.0)])
def test_the_composite_of_a_tube_twice_is_odd(make, tube: str, bias: float,
                                              ug2: Optional[float]) -> None:
    """About the bias, which stands on a level: nothing there, and as much
    below it as above, the other way."""
    composite = {round(p["ug1"], 3): p["ia_composite"]
                 for p in composite_characteristic(make(tube)[1], ug1_bias=bias,
                                                   ug2_filter=ug2)}
    assert composite[bias] == pytest.approx(0.0, abs=1e-9)
    above = [ug1 for ug1 in composite if ug1 > bias]
    assert len(above) >= 4
    for ug1 in above:
        assert composite[ug1] > 0
        assert composite[round(2.0 * bias - ug1, 3)] == pytest.approx(-composite[ug1])


class TestAPairOfTwoTubes:
    """The second tube carries a given share more current than the first."""

    @staticmethod
    def _second(points: List[Dict], share: float) -> List[Dict]:
        return [dict(p, ia=p["ia"] * (1.0 + share)) for p in points]

    @pytest.mark.parametrize("make, tube, bias, ub", [
        (quick_triode, "12AU7", -10.0, 250), (quick_pentode, "EL84", -7.5, 300)])
    def test_the_second_harmonic_comes_back(self, make, tube: str, bias: float,
                                            ub: float) -> None:
        points = make(tube)[1]
        line = PushPullLoadLine(ub=ub, ra_aa=8.0)
        alike = sweep_pp_amplitude(points, line, ug1_bias=bias)
        unlike = sweep_pp_amplitude(points, line, ug1_bias=bias,
                                    points_b=self._second(points, 0.15))
        assert len(alike) > 3 and len(unlike) > 3
        assert max(row["hd2"] for row in alike) == pytest.approx(0.0, abs=1e-6)
        # at the swing the panel reads: an EL84 twice brings 0.5 %, the
        # triodes 1
        assert unlike[-1]["hd2"] > 0.3

    def test_the_balance_is_off_by_as_much_as_the_tubes(self) -> None:
        points = quick_triode("12AU7")[1]
        line = PushPullLoadLine(ub=250, ra_aa=8.0)
        off = [pp_distortion(points, line, -10.0, points_b=self._second(points, share),
                             half_swing=4.0)["balance_error"] for share in (0.0, 0.1, 0.2)]
        assert off[0] == pytest.approx(0.0, abs=1e-6)
        assert off[2] == pytest.approx(2.0 * off[1], rel=0.1)


# ═══════════════════════════════════════════════════════════════════
#  A load behind a transformer
# ═══════════════════════════════════════════════════════════════════

class TestTheRestPointBehindAWinding:

    @pytest.mark.parametrize("tube, winding, bias, ug2", [
        ("law", 0.2, -7.0, 0.0), ("law", 2.0, -5.0, 0.0), ("EL84", 0.1, -7.5, 250.0)])
    def test_it_lies_where_the_winding_and_the_tube_agree(
            self, tube: str, winding: float, bias: float, ug2: float) -> None:
        model, points = ((LawTriode(), make_triode_points()) if tube == "law"
                         else quick_pentode(tube))
        ua, ia = data_rest_point(points, TransformerLoadLine(ub=250.0, ra_ac=5.0, ra_dc=winding), bias)
        rest = stage_of(model, 250.0, winding, bias, 0.1, ug2)
        assert (ua, ia) == (pytest.approx(rest["ua_0"], rel=0.002),
                            pytest.approx(rest["ia_0"], rel=0.005))

    def test_without_points_there_is_none(self) -> None:
        assert data_rest_point([], TransformerLoadLine(ub=250.0, ra_ac=5.0, ra_dc=0.1), BIAS_V) is None


class TestAStageBehindATransformer:

    @staticmethod
    def _by_hand(swing: float, load: float = 10.0, bias: float = XFMR_BIAS_V) -> Dict:
        return stage_of(LawTriode(), 250.0, load, bias, swing, ra_dc=0.2)

    @pytest.fixture(scope="class")
    def points(self) -> List[Dict]:
        return make_triode_points(n_ua=79)

    def test_the_signal_goes_along_the_line_of_the_load(self, points) -> None:
        """Through the rest point, at the slope of the load, to both sides
        of the supply. Without a bias there is no rest point to pass."""
        rest = self._by_hand(1.0)
        crossings = find_intersections(points, XFMR, ug1_bias=XFMR_BIAS_V)
        assert min(p["ua"] for p in crossings) < 200.0 < 280.0 < max(
            p["ua"] for p in crossings)
        for p in crossings:
            assert p["ia"] == pytest.approx(
                rest["ia_0"] - (p["ua"] - rest["ua_0"]) / 10.0, abs=0.02)
        assert find_intersections(points, XFMR) != crossings

    def test_over_the_swing(self, points) -> None:
        rows = sweep_amplitude(points, XFMR, ug1_bias=XFMR_BIAS_V, steps=6)
        assert len(rows) >= 5
        for row in rows:
            wanted = self._by_hand(row["half_swing"])
            assert row["pout_mw"] == pytest.approx(wanted["pout_mw"], rel=0.01)
            assert row["thd"] == pytest.approx(wanted["thd"], abs=0.1)

    def test_over_the_load(self, points) -> None:
        rows = sweep_ra(points, ub=250.0, ra_min=5.0, ra_max=20.0, steps=4,
                        ug1_bias=XFMR_BIAS_V, half_swing=2.0, transformer=True, ra_dc=0.2)
        assert [row["ra"] for row in rows] == pytest.approx([5.0, 10.0, 15.0, 20.0])
        for row in rows:
            wanted = self._by_hand(2.0, load=row["ra"])
            assert row["pout_mw"] == pytest.approx(wanted["pout_mw"], rel=0.01)
            assert row["thd"] == pytest.approx(wanted["thd"], abs=0.1)
            assert row["gain"] == pytest.approx(wanted["gain"], rel=0.01)


# ═══════════════════════════════════════════════════════════════════
#  The cathode resistor of a pentode, a screen that was not measured
# ═══════════════════════════════════════════════════════════════════

def test_a_screen_level_nobody_measured_takes_all_the_points() -> None:
    points = quick_pentode("EL84")[1]
    line = ResistiveLoadLine(ub=300, ra=5.0)
    assert find_intersections(points, line, ug2_filter=999.0) == find_intersections(points, line)
    assert composite_characteristic(points, ug1_bias=-7.5, ug2_filter=999.0) == (
        composite_characteristic(points, ug1_bias=-7.5))


# ═══════════════════════════════════════════════════════════════════
#  The swing of the two tones
# ═══════════════════════════════════════════════════════════════════

class TestIMDHalfSwing:

    @pytest.fixture(scope="class")
    def crossings(self) -> List[Dict]:
        return find_intersections(quick_triode("12AU7")[1], ResistiveLoadLine(ub=250, ra=10.0))

    def test_the_products_follow_the_swing(self, crossings) -> None:
        """Half the swing of the auto one gives about half its second-order
        products: the tube is close to a square law there."""
        wide = compute_imd(crossings, ug1_bias=-8.0, half_swing=None)
        narrow = compute_imd(crossings, ug1_bias=-8.0, half_swing=wide["half_swing"] / 2.0)
        assert narrow["half_swing"] == pytest.approx(wide["half_swing"] / 2.0)
        assert narrow["levels"] < wide["levels"]
        assert narrow["imd2"] == pytest.approx(wide["imd2"] / 2.0, rel=0.1)

    def test_a_swing_of_too_few_levels_gives_none(self, crossings) -> None:
        """The levels stand 2 V apart, and +-2 V around -8 V hold three."""
        assert compute_imd(crossings, ug1_bias=-8.0, half_swing=2.0) is None

    def test_one_wider_than_the_levels_is_the_widest_they_hold(self, crossings) -> None:
        held = compute_imd(crossings, ug1_bias=-8.0, half_swing=100.0)
        widest = compute_imd(crossings, ug1_bias=-8.0, half_swing=None)
        assert (held["imd2"], held["imd3"]) == (
            pytest.approx(widest["imd2"]), pytest.approx(widest["imd3"]))


# ═══════════════════════════════════════════════════════════════════
#  Scans of real tubes
# ═══════════════════════════════════════════════════════════════════

class TestScansOfRealTubes:
    """EL84s measured by the device: their curves end at the limits of the
    tube and at 250 V of the anode, so the stages are ones they hold."""

    @pytest.mark.parametrize("name", [
        "pentode_EL84_ER_L1_real.json", "pentode_EL84_ER_L2_real.json"])
    def test_a_pentode(self, name: str) -> None:
        points = load_points(name)
        line = TransformerLoadLine(ub=180.0, ra_dc=0.05, ra_ac=5.2)
        crossings = find_intersections(points, line, ug2_filter=250.0, ug1_bias=BIAS_V)
        dist = compute_distortion(crossings, ug1_bias=BIAS_V)
        # 33 mA by the reference set of the type, at a swing of two volts
        assert load_model("EL84").ia(178.0, BIAS_V, 250.0) == pytest.approx(
            dist["ia_0"], rel=0.25)
        assert dist["half_swing"] == pytest.approx(2.0, abs=0.1)
        assert dist["thd"] < 5.0
        assert 500.0 < dist["pout_mw"] < 900.0

    @pytest.mark.parametrize("name", [
        "triode_EL84_SOVTEK_L1_real.json", "triode_EL84_ER_L1_real.json"])
    def test_a_pentode_as_a_triode(self, name: str) -> None:
        """Philips gives 34 mA at 250 V and 270 Ohm (-9.2 V) into 3.5 kOhm."""
        points = load_points(name)
        line = TransformerLoadLine(ub=250.0, ra_dc=0.05, ra_ac=3.5)
        crossings = find_intersections(points, line, ug1_bias=-9.2)
        dist = compute_distortion(crossings, ug1_bias=-9.2)
        assert dist["ia_0"] == pytest.approx(34.0, rel=0.25)
        assert dist["thd"] < 2.0
        stage = compute_stage_params(crossings, line, ug1_bias=-9.2, points=points)
        # mu 19 and some two kilohms of its own
        assert 10.0 < stage["gain"] < 14.0
        assert 1.0 < stage["ra"] < 3.0
