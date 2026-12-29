"""Tests for compute_distortion_dft() — DFT-based HD analysis.

The harmonics it reads, beside the other methods -- test_distortion_cross.py;
the rest point it names -- test_dft_rest_point.py.
"""

import pytest

from lm19.amplifier import compute_distortion_dft, ResistiveLoadLine
from lm19.constants import (
    TOPOLOGY_TRIODE,
)
from lm19.amplifier.constants import (
    HD_METHOD_DFT,
    MIN_SWING_V,
)


class SimpleModel:
    """Minimal tube model for testing: Ia = func(Ug1), independent of Ua."""
    topology = TOPOLOGY_TRIODE
    model_type = "test"
    name = "test"
    pa_max = 12.0
    uh = 6.3
    ih = 0.7

    def __init__(self, func):
        self._func = func

    def ia(self, ua, ug1, ug2=0.0):
        return max(0.0, self._func(ug1))

    def ig2(self, ua, ug1, ug2):
        return 0.0

    def generate_scan(self, grid):
        return []

    def params_dict(self):
        return {}


class RealisticModel:
    """Model where Ia depends on both Ua and Ug1 (resistive load line coupling)."""
    topology = TOPOLOGY_TRIODE
    model_type = "test"
    name = "test_realistic"
    pa_max = 12.0
    uh = 6.3
    ih = 0.7

    def __init__(self, mu=20.0, ra_internal=5.0):
        self._mu = mu
        self._ra = ra_internal  # internal plate resistance in kΩ

    def ia(self, ua, ug1, ug2=0.0):
        # Simplified triode: Ia = (mu*Ug1 + Ua) / (ra * 1000)
        # with cutoff at Ia < 0
        return max(0.0, (self._mu * (ug1 + 7.0) + ua) / (self._ra * 1.0))

    def ig2(self, ua, ug1, ug2):
        return 0.0

    def generate_scan(self, grid):
        return []

    def params_dict(self):
        return {}


def _ll(ub=250.0, ra=5.0):
    return ResistiveLoadLine(ub, ra)


# ═══════════════════════════════════════════════════════════════════
# Stability across FFT sizes
# ═══════════════════════════════════════════════════════════════════

class TestStability:
    """Results should be stable across different n_samples."""

    @pytest.mark.parametrize("n_samples", [256, 512, 1024, 2048])
    def test_stable_hd2_across_fft_sizes(self, n_samples):
        model = SimpleModel(lambda ug1: 10.0 + 2.0 * (ug1 + 7.0) + 0.3 * (ug1 + 7.0) ** 2)
        r = compute_distortion_dft(model, _ll(), ug1_bias=-7.0, half_swing=3.0,
                                    n_samples=n_samples)
        assert r["hd2"] == pytest.approx(22.5, rel=1e-6)
        assert r["n_samples"] == n_samples

    def test_custom_max_harmonic(self):
        model = SimpleModel(lambda ug1: 10.0 + 2.0 * (ug1 + 7.0))
        r = compute_distortion_dft(model, _ll(), ug1_bias=-7.0, half_swing=3.0,
                                    max_harmonic=5)
        assert r is not None
        assert "hd5" in r
        assert "hd6" not in r


# ═══════════════════════════════════════════════════════════════════
# Boundary cases
# ═══════════════════════════════════════════════════════════════════

class TestBoundary:
    """Edge cases."""

    @pytest.mark.parametrize("swing, read", [
        (0.0, False), (0.5 * MIN_SWING_V, False), (MIN_SWING_V, True)])
    def test_the_smallest_swing_read(self, swing, read):
        """At the threshold the swing set is read, below it there is none."""
        model = RealisticModel(mu=20.0, ra_internal=5.0)
        r = compute_distortion_dft(model, _ll(250.0, 5.0), ug1_bias=-7.0, half_swing=swing)
        assert (r is not None) is read
        assert r is None or r["pout_mw"] > 0


# ═══════════════════════════════════════════════════════════════════
# Realistic model (Ua-dependent)
# ═══════════════════════════════════════════════════════════════════

class TestRealisticModel:
    """Model where Ia depends on Ua exercises the iterative solver."""

    @pytest.mark.parametrize("swing", [2.0, 3.0, 9.0])
    def test_a_linear_stage_worked_out_by_hand(self, swing):
        """Ua/5 kOhm at rest on 5 kOhm from 250 V: 125 V and 25 mA, whatever
        the swing. A volt of the grid moves 20 V through the tube and the
        load, 2 mA: 4*A mA by 20*A V from peak to peak, 10*A^2 mW. The DFT
        finds no harmonics of a linear stage, and invents none."""
        model = RealisticModel(mu=20.0, ra_internal=5.0)
        r = compute_distortion_dft(model, _ll(250.0, 5.0), ug1_bias=-7.0,
                                   half_swing=swing)
        assert (r["ua_0"], r["ia_0"]) == pytest.approx((125.0, 25.0))
        assert r["pout_mw"] == pytest.approx(10.0 * swing ** 2, rel=1e-6)
        assert r["thd"] == pytest.approx(0.0, abs=1e-6)


# ═══════════════════════════════════════════════════════════════════
# Metadata
# ═══════════════════════════════════════════════════════════════════

class TestMetadata:
    """Result dict should have correct metadata."""

    @pytest.mark.parametrize("ub, supplied", [(250.0, (2500.0, 3.6)), (None, (None, None))])
    def test_the_power_taken_and_the_share_given(self, ub, supplied):
        """10 mA at rest, and 12 mA by 60 V from peak to peak in the load:
        90 mW of the 2.5 W a supply of 250 V gives, where it is named."""
        model = SimpleModel(lambda ug1: 10.0 + 2.0 * (ug1 + 7.0))
        r = compute_distortion_dft(model, _ll(), ug1_bias=-7.0, half_swing=3.0, ub=ub)
        assert r["method"] == HD_METHOD_DFT
        assert (r["pdc_mw"], r["eta_pct"]) == (
            supplied if ub is None else pytest.approx(supplied))
