"""Pre-validation physics fixes: transfer-at-supply,
dynamic AC-reach ceiling, fundamental-power / average-Pa fields.

1. ``_build_transfer_curve(ua_ref=Ub)`` — Ia interpolated AT the supply
   voltage (standard transfer-characteristic quick method) instead of the
   legacy mean over the whole Ua sweep, which understated triode Iq ~2.4×
   and skewed Pa checks / p_classA_w / amp_class on the PP data path.
2. ``find_intersections_model`` transformer/PP branches extend the Ua scan
   to the AC line's zero-current reach (Ua_q + Iq·Ra) — a fixed caller
   ceiling silently truncated deep-bias intersections.
3. ``pout_fund_mw`` (SE + PP DFT) — fundamental-only power for
   like-for-like comparison with external references (LTspice .four).
4. ``pa_avg_mw`` (PP DFT) — per-tube average dissipation under signal;
   informational field only, the Pa constraint still checks the Q-point.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pytest
from scipy.optimize import brentq

from lm19.amplifier import (
    PushPullLoadLine,
    ResistiveLoadLine,
    TransformerLoadLine,
    compute_distortion_dft,
    compute_distortion_dft_pp,
    find_intersections_model,
    pp_distortion,
)
from lm19.amplifier.pair_composite import _build_transfer_curve
from lm19.tube_model_base import model_ia_array
from lm19.tube_sim import load_model, quick_triode

from tests._fixtures import stage_of

# ── module local constants ──
_UB = 250.0
# Synthetic strongly-Ua-dependent curve: Ia = 0.1·Ua at every Ug1 level —
# average over Ua 0..300 gives 15 mA, Ia(250) gives 25 mA: cleanly separates
# the two definitions.
_SLOPE_MA_PER_V = 0.1
# samples of a period in the pair worked out by hand
_PERIOD = 256


def _ua_dependent_points() -> list:
    pts = []
    for ug1 in (-12.0, -10.0, -8.0, -6.0):
        for ua in np.arange(0.0, 301.0, 50.0):
            pts.append({"ua": float(ua), "ug1": ug1,
                        "ia": _SLOPE_MA_PER_V * float(ua), "ug2": 0.0})
    return pts


class TestTransferAtSupply:
    def test_ua_ref_interpolates_at_supply(self) -> None:
        """With ua_ref the curve is Ia(ua_ref), NOT the sweep average —
        fails under a revert to averaging (25 vs 15 mA)."""
        _, ia = _build_transfer_curve(_ua_dependent_points(), ua_ref=_UB)
        assert np.allclose(ia, _SLOPE_MA_PER_V * _UB)

    def test_legacy_none_keeps_averaging(self) -> None:
        """API compat: ua_ref=None preserves the documented mean."""
        _, ia = _build_transfer_curve(_ua_dependent_points(), ua_ref=None)
        expected = _SLOPE_MA_PER_V * float(
            np.mean(np.arange(0.0, 301.0, 50.0)))
        assert np.allclose(ia, expected)

    def test_pp_iq_matches_true_supply_current_triode(self) -> None:
        """End-to-end: pp_distortion's iq_per_tube == Ia(Ub, bias) from
        the raw 12AU7 curves. The averaged definition gave ~0.41× of it —
        understating Pa = Ub·Iq by ~2.4×."""
        _, pts = quick_triode("12AU7")
        lv: dict = {}
        for p in pts:
            lv.setdefault(round(p["ug1"], 1), []).append((p["ua"], p["ia"]))
        curve = sorted(lv[-10.0])

        def on_curve(ua: float) -> float:
            return float(np.interp(
                ua, [a for a, _ in curve], [b for _, b in curve]))

        # a winding without resistance: the tube rests at the supply
        ll = PushPullLoadLine(ub=_UB, ra_aa=8.0, ra_dc=0.0)
        d = pp_distortion(pts, ll, ug1_bias=-10.0, half_swing=5.0)
        assert d is not None
        true_iq = on_curve(_UB)
        assert d["iq_per_tube"] == pytest.approx(true_iq, rel=1e-6)
        assert true_iq > 5.0                    # sanity: tube conducts

        # with resistance it rests where the curve meets the DC line —
        # below the supply by what the rest current drops
        ra_dc = 1.0
        wound = pp_distortion(
            pts, PushPullLoadLine(ub=_UB, ra_aa=8.0, ra_dc=ra_dc),
            ug1_bias=-10.0, half_swing=5.0)
        iq = wound["iq_per_tube"]
        assert iq == pytest.approx(on_curve(_UB - iq * ra_dc), rel=1e-6)
        assert true_iq - iq > 0.3


class TestDynamicAcReach:
    def test_deep_bias_isects_beyond_fixed_ceiling(self) -> None:
        """Hot Iq × big Ra_ac: the AC line reaches Ua_q + Iq·Ra ≈ 700 V.
        The scan must extend past the caller's 500 V ceiling — under a
        revert (fixed linspace top) the family tops out at 500 V."""
        el84 = load_model("EL84")
        ll = TransformerLoadLine(ub=250.0, ra_dc=0.1, ra_ac=10.0)
        isects = find_intersections_model(
            el84, ll, [-12.0, -10.0, -8.0, -6.0, -4.0], ug2=250.0,
            ua_range=(1.0, 500.0), ug1_bias=-6.5)
        assert len(isects) >= 4
        assert max(p["ua"] for p in isects) > 500.0

    def test_resistive_range_untouched(self) -> None:
        """No ug1_bias / resistive line → the passed range is respected."""
        el84 = load_model("EL84")
        ll = ResistiveLoadLine(250.0, 5.0)
        isects = find_intersections_model(
            el84, ll, [-8.0, -6.0], ug2=250.0, ua_range=(1.0, 400.0))
        assert all(p["ua"] <= 400.0 for p in isects)


def _pair_by_hand(model: Any, line: PushPullLoadLine, bias: float, swing: float,
                  ug2: float) -> Dict[str, float]:
    """Two equal tubes on the two halves of a winding, sample by sample. The
    voltage on a half is the one at which the load takes the difference of
    their currents; it is found by halving the interval, the difference
    falling as the voltage grows."""
    phase = 2.0 * np.pi * np.arange(_PERIOD) / _PERIOD
    grid = swing * np.cos(phase)
    iq = brentq(lambda i: model.ia(line.ub - line.ra_dc * i, bias, ug2) - i, 0.0, 500.0)
    rest = line.ub - line.ra_dc * iq
    low, high = np.full(_PERIOD, -rest), np.full(_PERIOD, rest)
    for _ in range(60):
        half = (low + high) / 2.0
        ia_a = model_ia_array(model, rest - half, bias + grid, ug2)
        ia_b = model_ia_array(model, rest + half, bias - grid, ug2)
        more = line.ra_per_tube * (ia_a - ia_b) > half
        low, high = np.where(more, half, low), np.where(more, high, half)
    load = half / line.ra_per_tube
    first = 2.0 * abs(np.fft.rfft(load)[1]) / _PERIOD
    return {
        "iq_per_tube": iq,
        "pout_mw": float((load.max() - load.min()) ** 2 * line.ra_per_tube / 8.0),
        "pout_fund_mw": float(first ** 2 * line.ra_per_tube / 2.0),
        "pa_avg_mw": float(((rest - half) * ia_a).mean()),
    }


class TestFundamentalAndAvgPaFields:
    """The power of the peaks and that of the fundamental. A stage driven
    into compression flattens the tops of its wave, and the peaks tell less
    than the fundamental, the figure other tools report."""

    @pytest.mark.parametrize("bias, swing, flattened", [
        (-7.0, 1.0, False), (-9.0, 8.0, True)])
    def test_of_a_stage(self, bias: float, swing: float, flattened: bool) -> None:
        el84 = load_model("EL84")
        dist = compute_distortion_dft(
            el84, ResistiveLoadLine(300.0, 5.0), ug1_bias=bias, half_swing=swing,
            ug2=250.0, ub=300.0)
        wanted = stage_of(el84, 300.0, 5.0, bias, swing, ug2=250.0)
        for key in ("pout_mw", "pout_fund_mw"):
            assert dist[key] == pytest.approx(wanted[key], rel=1e-3), key
        assert (wanted["pout_fund_mw"] > 1.05 * wanted["pout_mw"]) is flattened

    @pytest.mark.parametrize("bias, swing, flattened", [
        (-9.0, 0.5, False), (-11.0, 9.0, True)], ids=["class A", "into class AB"])
    def test_of_a_pair(self, bias: float, swing: float, flattened: bool) -> None:
        el84 = load_model("EL84")
        line = PushPullLoadLine(ub=300.0, ra_aa=8.0, ra_dc=0.1)
        dist = compute_distortion_dft_pp(
            el84, line, ug1_bias=bias, half_swing=swing, ug2=300.0)
        wanted = _pair_by_hand(el84, line, bias, swing, 300.0)
        for key, figure in wanted.items():
            assert dist[key] == pytest.approx(figure, rel=2e-3), key
        assert (wanted["pout_fund_mw"] > 1.05 * wanted["pout_mw"]) is flattened

    def test_a_pair_hardly_driven_takes_what_it_takes_at_rest(self) -> None:
        """Class A: the dissipation under a tiny swing is that of the rest
        point, the supply times the current."""
        dist = compute_distortion_dft_pp(
            load_model("EL84"), PushPullLoadLine(ub=300.0, ra_aa=8.0, ra_dc=0.1),
            ug1_bias=-9.0, half_swing=0.5, ug2=300.0)
        assert dist["pa_avg_mw"] == pytest.approx(300.0 * dist["iq_per_tube"], rel=0.05)
