"""Tests for tube simulator (tube_sim.py)."""

import numpy as np
import pytest

from lm19.tube_sim import (
    ScanGrid,
    load_model,
    fit_koren,
    quick_triode,
    quick_pentode,
    TRIODE_PRESETS,
    PENTODE_PRESETS,
)
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
)


class TestTubeModel:
    """Tests for TubeModel core methods."""

    def test_triode_ia_positive(self):
        model = load_model("12AX7")
        ia = model.ia(ua=250, ug1=-2.0)
        assert ia > 0
        assert ia < 10

    def test_triode_ia_cutoff(self):
        model = load_model("12AX7")
        ia = model.ia(ua=100, ug1=-10.0)
        assert ia < 0.01

    def test_triode_ia_increases_with_ua(self):
        model = load_model("12AU7")
        ia_100 = model.ia(ua=100, ug1=-5.0)
        ia_200 = model.ia(ua=200, ug1=-5.0)
        assert ia_200 > ia_100

    def test_triode_ia_increases_with_ug1(self):
        model = load_model("12AU7")
        ia_neg8 = model.ia(ua=200, ug1=-8.0)
        ia_neg2 = model.ia(ua=200, ug1=-2.0)
        assert ia_neg2 > ia_neg8

    def test_pentode_ia_positive(self):
        model = load_model("EL84")
        ia = model.ia(ua=250, ug1=-7.0, ug2=250)
        assert ia > 0
        assert ia < 100

    def test_pentode_ig2_positive(self):
        model = load_model("EL34")
        ig2 = model.ig2(ua=200.0, ug1=-10.0, ug2=250)
        assert ig2 > 0

    def test_triode_ig2_zero(self):
        model = load_model("12AX7")
        assert model.ig2(ua=200.0, ug1=-2.0, ug2=0) == 0.0

    def test_topology_correct(self):
        assert load_model("12AX7").topology == TOPOLOGY_TRIODE
        assert load_model("EL34").topology == TOPOLOGY_PENTODE


class TestScanGeneration:
    """Tests for generate_scan."""

    def test_triode_scan_point_count(self):
        model = load_model("12AX7")
        grid = ScanGrid(ua=(0, 300, 100), ug1=(-4, 0, 2))
        pts = model.generate_scan(grid)
        assert len(pts) == 4 * 3

    def test_pentode_scan_point_count(self):
        model = load_model("EL34")
        grid = ScanGrid(ua=(0, 200, 100), ug1=(-10, 0, 5), ug2=(200, 300, 100))
        pts = model.generate_scan(grid)
        assert len(pts) == 3 * 3 * 2

    def test_scan_format(self):
        _model, pts = quick_triode("12AX7")
        required_keys = {"ua", "ug1", "ug2", "ia", "ig2", "uh", "ih"}
        for p in pts:
            assert required_keys.issubset(p.keys())

    def test_triode_connected_pentode(self):
        model = load_model("EL34")
        grid = ScanGrid(
            ua=(50, 200, 50), ug1=(-20, -10, 5),
            ug2_track_ua=True, ug2_offset=0,
        )
        pts = model.generate_scan(grid)
        for p in pts:
            assert abs(p["ug2"] - p["ua"]) < 0.01

    def test_a_tied_screen_stands_off_its_anode_by_the_offset(self):
        """... and its currents are those of the tube at that voltage."""
        model = load_model("EL34")
        points = model.generate_scan(ScanGrid(
            ua=(50, 150, 50), ug1=(-10, -5, 5), ug2_track_ua=True, ug2_offset=12.0))
        assert len(points) == 6
        for p in points:
            screen_v = p["ua"] + 12.0
            assert p["ug2"] == screen_v
            assert p["ia"] == model.ia(p["ua"], p["ug1"], screen_v)
            assert p["ig2"] == model.ig2(p["ua"], p["ug1"], screen_v)

    def test_pentode_multi_ug2(self):
        model = load_model("EL84")
        grid = PENTODE_PRESETS["EL84_multi_ug2"]
        pts = model.generate_scan(grid)
        ug2_values = sorted(set(round(p["ug2"]) for p in pts))
        assert len(ug2_values) >= 3

    def test_all_ia_non_negative(self):
        _model, pts = quick_triode("12AU7")
        assert all(p["ia"] >= 0 for p in pts)

    def test_all_ig2_non_negative(self):
        _model, pts = quick_pentode("EL34")
        assert all(p["ig2"] >= 0 for p in pts)


class TestLoadModel:
    """Tests for load_model with aliases."""

    def test_load_by_primary_name(self):
        model = load_model("12AX7")
        assert model is not None
        assert model.name == "12AX7"

    def test_load_by_alias(self):
        model = load_model("ECC83")
        assert model is not None
        assert model.name == "12AX7"

    def test_load_pentode(self):
        model = load_model("6P14P")
        assert model is not None
        assert model.topology == TOPOLOGY_PENTODE

    def test_load_unknown_returns_none(self):
        assert load_model("NONEXISTENT_TUBE") is None

    def test_all_triode_presets_loadable(self):
        for name in TRIODE_PRESETS:
            model = load_model(name)
            assert model is not None, f"Cannot load {name}"

    def test_all_pentode_presets_loadable(self):
        for name in PENTODE_PRESETS:
            if name.endswith("_triode_connected") or name.endswith("_multi_ug2"):
                base = name.split("_")[0]
            else:
                base = name
            model = load_model(base)
            assert model is not None, f"Cannot load {base}"


class TestQuickHelpers:
    """Tests for quick_triode / quick_pentode convenience functions."""

    def test_quick_triode_default(self):
        model, pts = quick_triode()
        assert model.name == "12AX7"
        assert len(pts) > 0

    def test_quick_pentode_default(self):
        model, pts = quick_pentode()
        assert model.name == "EL84"
        assert len(pts) > 0

    def test_quick_triode_6sn7(self):
        model, pts = quick_triode("6SN7")
        assert model.topology == TOPOLOGY_TRIODE
        assert any(p["ia"] > 1 for p in pts)

    def test_quick_pentode_kt88(self):
        model, pts = quick_pentode("KT88")
        assert model.topology == TOPOLOGY_PENTODE
        assert len(pts) > 50

    def test_quick_triode_unknown_raises(self):
        with pytest.raises(ValueError, match="NOPE"):
            quick_triode("NOPE")

    def test_quick_pentode_unknown_raises(self):
        with pytest.raises(ValueError, match="NOPE"):
            quick_pentode("NOPE")


# ===================================================================
# Koren pentode round-trip fit
# ===================================================================

# ===================================================================
# Koren Ig2 error fields
# ===================================================================

# ===================================================================
# Koren noisy data
# ===================================================================

class TestKorenNoisyData:
    """Koren fitter robustness on noisy data."""

    @pytest.fixture(scope="class")
    def noisy_triode_fit(self):
        rng = np.random.RandomState(42)
        _, pts = quick_triode("12AX7")
        for p in pts:
            noise = 1.0 + rng.normal(0, 0.02)  # ±2%
            p["ia"] = max(p["ia"] * noise, 0.0)
        return fit_koren(pts, TOPOLOGY_TRIODE)

    def test_rms_bounded(self, noisy_triode_fit):
        assert noisy_triode_fit.rms_error < 0.5, \
            f"RMS = {noisy_triode_fit.rms_error:.2f} mA"

    def test_mu_recovery(self, noisy_triode_fit):
        mu = noisy_triode_fit.params["mu"]
        assert abs(mu - 100.0) / 100.0 < 0.3, f"µ = {mu:.1f}"

    @pytest.fixture(scope="class")
    def noisy_pentode_fit(self):
        rng = np.random.RandomState(123)
        _, pts = quick_pentode("EL84")
        for p in pts:
            p["ia"] = max(p["ia"] * (1.0 + rng.normal(0, 0.03)), 0.0)
            p["ig2"] = max(p.get("ig2", 0) * (1.0 + rng.normal(0, 0.03)), 0.0)
        return fit_koren(pts, TOPOLOGY_PENTODE)

    def test_pentode_noisy_rms(self, noisy_pentode_fit):
        assert noisy_pentode_fit.rms_error < 3.0, \
            f"RMS = {noisy_pentode_fit.rms_error:.2f} mA"

    def test_pentode_noisy_mu(self, noisy_pentode_fit):
        mu = noisy_pentode_fit.params["mu"]
        assert 5.0 < mu < 50.0, f"µ = {mu:.1f}"


# ===================================================================
# Koren numerical safety
# ===================================================================

class TestKorenNumericalSafety:
    """Edge cases: Ua=0, extreme Ug1, extreme Ua."""

    def test_ua_zero_triode(self):
        """Ua=0 should not crash, Ia should be ~0."""
        model = load_model("12AX7")
        ia = model.ia(ua=0.0, ug1=-2.0)
        assert np.isfinite(ia)
        assert ia >= 0

    def test_ua_zero_pentode(self):
        """Ua=0 pentode should not crash."""
        model = load_model("EL84")
        ia = model.ia(ua=0.0, ug1=-7.0, ug2=250.0)
        assert np.isfinite(ia)
        assert ia >= 0

    def test_ug2_zero_pentode(self):
        """Ug2=0 should not crash."""
        model = load_model("EL84")
        ia = model.ia(ua=250.0, ug1=-7.0, ug2=0.0)
        assert np.isfinite(ia)

    def test_large_negative_ug1(self):
        """Very negative Ug1 should give ~0 current, not NaN."""
        model = load_model("12AX7")
        ia = model.ia(ua=300.0, ug1=-100.0)
        assert np.isfinite(ia)
        assert ia >= 0
        assert ia < 0.01

    def test_positive_ug1(self):
        """Positive Ug1 should not overflow."""
        model = load_model("12AX7")
        ia = model.ia(ua=300.0, ug1=5.0)
        assert np.isfinite(ia)
        assert ia > 0

    def test_very_large_ua(self):
        """Ua=1000V should not overflow."""
        model = load_model("EL34")
        ia = model.ia(ua=1000.0, ug1=-10.0, ug2=300.0)
        assert np.isfinite(ia)
        assert ia > 0


# ===================================================================
# Koren current conservation (pentode)
# ===================================================================

class TestKorenCurrentsAreNotNegative:
    """Ia and Ig2 are both non-negative for pentodes."""

    def test_ia_non_negative(self):
        model = load_model("EL84")
        for ug1 in [-15, -10, -5, -2, 0]:
            ia = model.ia(ua=250.0, ug1=float(ug1), ug2=250.0)
            assert ia >= 0, f"Negative Ia at Ug1={ug1}"

    def test_ig2_non_negative(self):
        model = load_model("EL34")
        for ug1 in [-30, -20, -10, -5, 0]:
            ig2 = model.ig2(ua=300.0, ug1=float(ug1), ug2=300.0)
            assert ig2 >= 0, f"Negative Ig2 at Ug1={ug1}"

    def test_ig2_decreases_with_negative_ug1(self):
        """More negative Ug1 → less Ig2."""
        model = load_model("EL34")
        ig2_0 = model.ig2(ua=300.0, ug1=0.0, ug2=300.0)
        ig2_20 = model.ig2(ua=300.0, ug1=-20.0, ug2=300.0)
        assert ig2_0 > ig2_20


# ===================================================================
# Koren fit edge cases
# ===================================================================

# ===================================================================
# Koren fit parameter recovery
# ===================================================================
