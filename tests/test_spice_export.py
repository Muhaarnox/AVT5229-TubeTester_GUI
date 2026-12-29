"""Unit tests for SPICE model fitting and export.

Datasets: "Next-Tube datasets", "loadline_plotter datasets",
"pypsucurvetrace / curvetracedata" — see SOURCES_INDEX.md.

Covers:
  - the currents worked out by hand in docs/SPICE_KOREN_MODELS.md
  - fits of the Tuparam + loadline_plotter datasets against the published sets
  - the circuit of an exported subcircuit
  - what the pipeline (fit_and_export_spice) makes of a scan it cannot fit

Test data: tests/spice_test_data/converted/*.json
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from lm19.spice_export import (
    _koren_ia,
    _koren_ia_pentode,
    _koren_ig2_pentode,
    _fit_koren_scipy,
    _fit_pentode_scipy,
    fit_and_export_spice,
    SpiceFitResult,
)
from lm19.spice_export._common import SubcircuitFile
from lm19.spice_export.koren import (
    _generate_pentode_subcircuit,
    _generate_triode_subcircuit,
)
from lm19.tube_params import TubeRefParams, TubeCaps, KorenParams
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
)
from tests._sub_text import circuit_of

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DATA_DIR = Path(__file__).parent / "spice_test_data" / "converted"
_FITTED_FROM_A = 1e-4      # a current under 0.1 mA is not fitted


def _load(filename):
    """Load a JSON test data file."""
    with open(DATA_DIR / filename, encoding="utf-8") as f:
        return json.load(f)


def _triode_arrays(data):
    """Extract ua, ug1, ia (Amps) arrays from triode JSON data."""
    pts = data["points"]
    ua = np.array([p["ua"] for p in pts], dtype=float)
    ug1 = np.array([p["ug1"] for p in pts], dtype=float)
    ia = np.array([p["ia"] for p in pts], dtype=float) / 1000.0  # mA → A
    return ua, ug1, ia


def _pentode_arrays(data):
    """Extract ua, ug1, ug2, ia (Amps), ig2 arrays from pentode JSON data."""
    pts = data["points"]
    ua = np.array([p["ua"] for p in pts], dtype=float)
    ug1 = np.array([p["ug1"] for p in pts], dtype=float)
    ug2 = np.array([p["ug2"] for p in pts], dtype=float)
    ia = np.array([p["ia"] for p in pts], dtype=float) / 1000.0  # mA → A
    ig2_raw = np.array([p.get("ig2") or 0.0 for p in pts], dtype=float) / 1000.0
    has_ig2 = bool(np.any(ig2_raw > 1e-5))
    return ua, ug1, ug2, ia, ig2_raw if has_ig2 else None


def _rms_pct(ia_pred, ia_meas):
    """Compute RMS error as percentage of max measured Ia."""
    diff = ia_pred - ia_meas
    rms = float(np.sqrt(np.mean(diff ** 2)))
    ia_max = float(np.max(np.abs(ia_meas)))
    if ia_max < 1e-9:
        return 100.0
    return 100.0 * rms / ia_max


# ======================================================================
# 1. Model equation verification
# ======================================================================

class TestTheNumbersOfTheDocument:
    """The currents docs/SPICE_KOREN_MODELS.md works out for published sets
    (the equations themselves -- tests/test_koren.py)."""

    @pytest.mark.parametrize("ua, ug1, said_ma, within", [
        (250.0, -2.0, 0.95, 0.15), (100.0, -1.0, 0.10, 0.05)])
    def test_a_12ax7(self, ua, ug1, said_ma, within):
        ia = _koren_ia(np.array([ua]), np.array([ug1]),
                       mu=100.0, ex=1.4, kg1=1060.0, kp=600.0, kvb=300.0)
        assert 1000.0 * ia[0] == pytest.approx(said_ma, abs=within)

    def test_a_6550(self):
        """454 mA of the anode and 32 of the screen at 300 V and no bias."""
        ug1, volts = np.array([0.0]), np.array([300.0])
        ia = _koren_ia_pentode(volts, ug1, volts,
                               mu=7.9, ex=1.35, kg1=890.0, kp=60.0, kvb=24.0)
        ig2 = _koren_ig2_pentode(ug1, volts, mu=7.9, ex=1.35, kg2=4200.0)
        assert 1000.0 * ia[0] == pytest.approx(454.0, abs=30.0)
        assert 1000.0 * ig2[0] == pytest.approx(32.0, abs=5.0)


# ======================================================================
# 2. Triode fitting tests
# ======================================================================

# The set published with the data, and how near a fit to so few points comes to
# it: mu to the first figure, Kvb and Kp trade against each other and are left.
@pytest.mark.parametrize("name, of_whom, within", [
    ("triode_12AX7AMitch", "expected_params", {"mu": 0.10, "ex": 0.10, "kg1": 0.10}),
    ("triode_7025", "expected_params", {"mu": 0.10}),
    ("triode_12AU7", "published_params", {"mu": 0.10, "ex": 0.10, "kg1": 0.10}),
    ("pentode_6550", "expected_params", {"mu": 0.35, "ex": 0.15, "kg1": 0.10})])
def test_a_fit_comes_near_the_set_its_data_came_with(name, of_whom, within):
    data = _load(f"{name}_tuparam.json")
    if data["topology"] == TOPOLOGY_PENTODE:
        ua, ug1, ug2, ia, _ig2 = _pentode_arrays(data)
        used = (ia > _FITTED_FROM_A) & (ug2 > 10)
        params, _cost, _ = _fit_pentode_scipy(ua[used], ug1[used], ug2[used], ia[used], None)
    else:
        params, _cost, _ = _fit_koren_scipy(*_triode_arrays(data))
    fitted = dict(zip(("mu", "ex", "kg1"), params))
    for number, share in within.items():
        assert fitted[number] == pytest.approx(data[of_whom][number], rel=share), number


def _miss_of_a_triode_fit(filename) -> float:
    """RMS of a fit to the curves of a data set, % of the highest current."""
    ua, ug1, ia = _triode_arrays(_load(filename))
    flows = ia > _FITTED_FROM_A
    ua, ug1, ia = ua[flows], ug1[flows], ia[flows]
    params, _cost, _ = _fit_koren_scipy(ua, ug1, ia)
    return _rms_pct(_koren_ia(ua, ug1, *params), ia)


@pytest.mark.parametrize("name, most", [
    ("12AT7_tuparam", 8.0), ("12AU7_tuparam", 8.0), ("12AU7A_tuparam", 8.0),
    ("12AX7ASYL_tuparam", 8.0), ("6DJ8Mitch_tuparam", 8.0), ("6SN7Sylv_tuparam", 8.0),
    # read off data sheets: many points, a wider miss
    ("ecc83_datasheet", 10.0), ("ecc82_datasheet", 10.0), ("ecc81_datasheet", 10.0),
    ("e88cc_datasheet", 10.0), ("ecc85_datasheet", 10.0), ("12ay7_datasheet", 10.0),
])
def test_a_triode_fit_follows_the_curves(name, most):
    assert _miss_of_a_triode_fit(f"triode_{name}.json") < most


# ======================================================================
# 3. Pentode fitting tests
# ======================================================================

def _miss_of_a_pentode_fit(name) -> float:
    ua, ug1, ug2, ia, ig2 = _pentode_arrays(_load(f"pentode_{name}_tuparam.json"))
    used = (ia > _FITTED_FROM_A) & (ug2 > 10)
    ua, ug1, ug2, ia = ua[used], ug1[used], ug2[used], ia[used]
    screen = ig2[used] if ig2 is not None else None
    params, _cost, _ = _fit_pentode_scipy(ua, ug1, ug2, ia, screen)
    return _rms_pct(_koren_ia_pentode(ua, ug1, ug2, *params[:5]), ia)


@pytest.mark.parametrize("name", ["6550", "6550A", "6550C", "6L6GB", "6L6GC",
                                  "EL34", "KT88"])
def test_a_pentode_fit_follows_the_curves(name):
    assert _miss_of_a_pentode_fit(name) < 10.0


# ======================================================================
# 4. Subcircuit generation tests
# ======================================================================

_A_TRIODE = KorenParams(mu=100.0, ex=1.4, kg1=1060.0, kp=600.0, kvb=300.0)
_FIT_OF_A_TRIODE = dict(rms_error=0.5, max_error=1.2, n_points=50, backend="scipy")
_A_PENTODE = KorenParams(mu=7.9, ex=1.35, kg1=890.0, kp=60.0, kvb=24.0, kg2=4200.0)
_FIT_OF_A_PENTODE = dict(rms_error=5.0, max_error=15.0, n_points=30, backend="scipy")
_NUMBERS_OF_A_TRIODE = "MU=100.0000 EX=1.4000 KG1=1060.0000 KP=600.0000 KVB=300.0000"
_NUMBERS_OF_A_PENTODE = "MU=7.9000 EX=1.3500 KG1=890.0000 KG2=4200.0000 KP=60.0000 KVB=24.0000"
_SOURCES_OF_A_TRIODE = ["E1 7 0", "RE1 7 0 1G", "G1 A K", "RCP A K 1G"]
_SOURCES_OF_A_PENTODE = [*_SOURCES_OF_A_TRIODE, "G2 G2 K", "R2 G2 K 1G"]
_GRID_CURRENT = ["R1 G 5 {RGI}", "D3 5 K DX", ".MODEL DX D(IS=1N RS=1 CJO=10PF TT=1N)"]


class TestTheCircuitOfASubcircuit:
    """Whole: an element that went, came or moved to another node is another
    circuit. What its sources draw -- test_the_spice_text_is_the_model.py."""

    def test_a_triode_alone(self):
        sub = _generate_triode_subcircuit(
            SubcircuitFile("TEST_12AX7", "12AX7", **_FIT_OF_A_TRIODE), _A_TRIODE)
        assert circuit_of(sub) == [
            f".SUBCKT TEST_12AX7 A G K PARAMS: {_NUMBERS_OF_A_TRIODE}",
            *_SOURCES_OF_A_TRIODE, ".ENDS TEST_12AX7"]
        assert sub.startswith(";")
        assert "RMS error = 0.50 mA" in sub and "Max error = 1.20 mA" in sub

    def test_a_pentode_alone(self):
        sub = _generate_pentode_subcircuit(
            SubcircuitFile("TEST_6550", "6550", **_FIT_OF_A_PENTODE), _A_PENTODE)
        assert circuit_of(sub) == [
            f".SUBCKT TEST_6550 A G K G2 PARAMS: {_NUMBERS_OF_A_PENTODE}",
            *_SOURCES_OF_A_PENTODE, ".ENDS TEST_6550"]
        assert "Fit quality (Ig2)" not in sub

    def test_a_triode_with_the_data_of_the_reference(self):
        """The capacitances and the resistor of the grid current; the set the
        reference holds is not what the file holds, and its source is not given
        for the fit."""
        ref = TubeRefParams(
            name="12AX7", topology=TOPOLOGY_TRIODE,
            koren=KorenParams(mu=100.0, ex=1.4, kg1=1060.0, kp=600.0, kvb=300.0),
            caps=TubeCaps(ccg=1.6, cgp=1.7, ccp=0.46), rgi=2000, source="Test")
        sub = _generate_triode_subcircuit(
            SubcircuitFile("X_12AX7", "12AX7", ref=ref, **_FIT_OF_A_TRIODE), _A_TRIODE)
        assert circuit_of(sub) == [
            f".SUBCKT X_12AX7 A G K PARAMS: {_NUMBERS_OF_A_TRIODE}"
            " CCG=1.6P CGP=1.7P CCP=0.46P RGI=2000",
            *_SOURCES_OF_A_TRIODE,
            "C1 G K {CCG}", "C2 G A {CGP}", "C3 A K {CCP}",
            *_GRID_CURRENT, ".ENDS X_12AX7"]
        assert all(f"({value} pF)" in sub for value in (1.6, 1.7, 0.46))
        assert ": Test" not in sub and "Model of the reference" not in sub

    def test_a_pentode_with_the_data_of_the_reference(self):
        """The capacitances of a pentode, not the three of a triode."""
        ref = TubeRefParams(
            name="EL34", topology=TOPOLOGY_PENTODE,
            koren=KorenParams(mu=11.0, ex=1.35, kg1=650.0, kp=60.0, kvb=24.0, kg2=4200.0),
            caps=TubeCaps(ccg1=15.0, ccg2=8.0, cpg1=0.7, cg1g2=0.5, ccp=8.0),
            rgi=1000)
        sub = _generate_pentode_subcircuit(
            SubcircuitFile("X_EL34", "EL34", ig2_rms=2.5, ref=ref, **_FIT_OF_A_PENTODE),
            _A_PENTODE)
        assert circuit_of(sub) == [
            f".SUBCKT X_EL34 A G K G2 PARAMS: {_NUMBERS_OF_A_PENTODE}"
            " CCG1=15.0P CCG2=8.0P CPG1=0.7P CG1G2=0.5P CCP=8.0P RGI=1000",
            *_SOURCES_OF_A_PENTODE,
            "C1 G K {CCG1}", "C4 G2 K {CCG2}", "C5 G2 G {CG1G2}", "C2 A G {CPG1}", "C3 A K {CCP}",
            *_GRID_CURRENT, ".ENDS X_EL34"]
        assert "Fit quality (Ig2): RMS = 2.50 mA" in sub


# ======================================================================
# 5. Full pipeline tests
# ======================================================================

class TestFullPipelineTriode:
    """End-to-end test of fit_and_export_spice for triodes."""

    def test_ecc83_full_pipeline(self, tmp_path):
        """ECC83 datasheet (85 points) → fit_and_export_spice → .sub file."""
        data = _load("triode_ecc83_datasheet.json")
        points = data["points"]
        # Simulate the format expected by fit_and_export_spice
        # (points already have ua, ug1, ia in mA)

        path = str(tmp_path / "tube.sub")
        result = fit_and_export_spice(
            path=path,
            tube_type="ECC83",
            points=points,
            topology=TOPOLOGY_TRIODE,
        )

        # Check result type
        assert isinstance(result, SpiceFitResult)
        assert result.model_type == TOPOLOGY_TRIODE
        assert "mu" in result.params
        assert "kvb" in result.params
        assert "kg2" not in result.params
        assert result.n_points > 20
        assert result.rms_error < 2.0, f"ECC83 pipeline RMS={result.rms_error:.2f} mA"

        # Check file was written and is valid SPICE
        assert os.path.exists(path)
        with open(path, encoding="utf-8") as f:
            content = f.read()
        assert ".SUBCKT" in content
        assert ".ENDS" in content
        assert "ECC83" in content


class TestPipelineEdgeCases:

    @pytest.mark.parametrize("point, count, topology", [
        ({"ua": 100.0, "ug1": 0.0, "ia": 1.0}, 2, TOPOLOGY_TRIODE),
        ({"ua": 100.0, "ug1": -5.0, "ia": 0.0}, 20, TOPOLOGY_TRIODE),
        ({"ua": 100.0, "ug1": 0.0, "ia": 50.0}, 20, TOPOLOGY_PENTODE)],
        ids=["two points", "no current", "a pentode without its screen voltage"])
    def test_a_scan_no_fit_is_made_to(self, tmp_path, point, count, topology):
        """Ten points that say something are the fewest."""
        with pytest.raises(RuntimeError, match="Not enough"):
            fit_and_export_spice(str(tmp_path / "tube.sub"), "TEST",
                                 [dict(point, ua=100.0 + 10.0 * i) for i in range(count)],
                                 topology=topology)


# ======================================================================
# 6. Fitter branch coverage (ref_koren, Ig2 data, initial guess edge cases)
# ======================================================================

class TestFitterWithRefKoren:
    """Test fitters when ref_koren initial guess is explicitly provided."""

    def test_triode_with_ref_koren(self):
        """Triode fitter with KorenParams seed should converge."""
        data = _load("triode_ecc83_datasheet.json")
        ua, ug1, ia = _triode_arrays(data)
        mask = ia > 0.0001
        ua, ug1, ia = ua[mask], ug1[mask], ia[mask]
        ref = KorenParams(mu=100.0, ex=1.4, kg1=1060.0, kp=600.0, kvb=300.0)
        params, cost, _ = _fit_koren_scipy(ua, ug1, ia, ref_koren=ref)
        ia_pred = _koren_ia(ua, ug1, *params)
        rms = _rms_pct(ia_pred, ia)
        assert rms < 10.0, f"With ref_koren: RMS={rms:.1f}%"

    def test_pentode_with_ref_koren_kg2_none(self):
        """Pentode fitter with ref_koren.kg2=None → should fallback to 4500."""
        data = _load("pentode_6550_tuparam.json")
        ua, ug1, ug2, ia, ig2 = _pentode_arrays(data)
        mask = (ia > 0.0001) & (ug2 > 10)
        # ref with kg2=None → _make_pentode_initial_guess uses 4500.0
        ref = KorenParams(mu=8.0, ex=1.35, kg1=890.0, kp=60.0, kvb=24.0, kg2=None)
        params, cost, _ = _fit_pentode_scipy(
            ua[mask], ug1[mask], ug2[mask], ia[mask], None, ref_koren=ref)
        mu = params[0]
        assert 3.0 < mu < 30.0, f"mu={mu:.2f}"


class TestPentodeFitterWithIg2Data:
    """Test pentode fitter when real Ig2 measurements are provided."""

    def test_synthetic_ig2_data(self):
        """Pentode fitter with synthetic Ig2 data should use combined residual."""
        # Generate synthetic data from known params
        mu, ex, kg1, kp, kvb, kg2 = 8.0, 1.35, 890.0, 60.0, 24.0, 4200.0
        ua = np.array([50, 100, 200, 300, 400, 50, 100, 200, 300, 400,
                        50, 100, 200, 300, 400], dtype=float)
        ug1 = np.array([0, 0, 0, 0, 0, -10, -10, -10, -10, -10,
                         -20, -20, -20, -20, -20], dtype=float)
        ug2 = np.full(15, 300.0)

        ia_true = _koren_ia_pentode(ua, ug1, ug2, mu, ex, kg1, kp, kvb)
        ig2_true = _koren_ig2_pentode(ug1, ug2, mu, ex, kg2)

        # Add small noise
        rng = np.random.RandomState(42)
        ia_noisy = ia_true + rng.normal(0, 0.001, len(ia_true))
        ig2_noisy = ig2_true + rng.normal(0, 0.0005, len(ig2_true))
        ia_noisy = np.maximum(ia_noisy, 0)
        ig2_noisy = np.maximum(ig2_noisy, 0)

        # Fit WITH Ig2 data
        params_with, cost_with, _ = _fit_pentode_scipy(
            ua, ug1, ug2, ia_noisy, ig2_noisy)
        # Fit WITHOUT Ig2 data
        params_without, cost_without, _ = _fit_pentode_scipy(
            ua, ug1, ug2, ia_noisy, None)

        # Both should produce reasonable mu
        assert 3 < params_with[0] < 20, f"mu with ig2={params_with[0]:.2f}"
        assert 3 < params_without[0] < 20, f"mu without ig2={params_without[0]:.2f}"

        # With Ig2 data the screen current is that of the tube, and without
        # it is a guess. (Not Kg2 itself: together with mu and the exponent it
        # gives the same curve over a quarter of its value, by the noise.)
        def screen_is_off_by(params) -> float:
            fitted = _koren_ig2_pentode(ug1, ug2, params[0], params[1], params[5])
            return float(np.max(np.abs(fitted - ig2_true)) / np.max(ig2_true))

        assert screen_is_off_by(params_with) < 0.02
        assert screen_is_off_by(params_with) < screen_is_off_by(params_without) / 3


class TestSubcircuitEdgeCases:
    """Test subcircuit generation edge cases."""

    def test_pentode_rgi_zero_fallback(self):
        """Pentode with rgi=0 in ref → should use 1000 as fallback."""
        ref = TubeRefParams(
            name="TEST", topology=TOPOLOGY_PENTODE,
            caps=TubeCaps(ccg=10.0, cgp=0.5, ccp=5.0),
            rgi=0,
        )
        sub = _generate_pentode_subcircuit(
            SubcircuitFile("TEST_P", "TEST_P", rms_error=5.0, max_error=10.0,
                           n_points=20, backend="scipy", ref=ref),
            KorenParams(mu=8.0, ex=1.35, kg1=890.0, kp=60.0, kvb=24.0, kg2=4500.0))
        # rgi=0 is falsy → fallback to 1000
        assert "RGI=1000" in sub
        # rgi=0 is falsy → should NOT have R1/D3
        assert "R1 G 5" not in sub

    def test_triode_ref_no_caps(self):
        """Triode with ref but caps=None → no cap ELEMENTS, but RGI declared.

        The {RGI} grid-stopper is emitted whenever rgi is truthy, so RGI must be
        declared in PARAMS even without caps (else: undefined-parameter netlist).
        """
        ref = TubeRefParams(
            name="TEST", topology=TOPOLOGY_TRIODE,
            caps=None, rgi=2000,
        )
        sub = _generate_triode_subcircuit(
            SubcircuitFile("TEST_T", "TEST_T", rms_error=1.0, max_error=2.0,
                           n_points=20, backend="scipy", ref=ref),
            KorenParams(mu=50.0, ex=1.3, kg1=500.0, kp=200.0, kvb=100.0))
        assert "C1 G K" not in sub  # no cap elements without caps
        # the grid stopper is there AND its RGI parameter declared
        assert "R1 G 5" in sub
        assert "D3 5 K DX" in sub
        assert "RGI=2000" in sub
        # Structural invariant: any {RGI} reference must have a declaration.
        if "{RGI}" in sub:
            assert "RGI=" in sub

    def test_pentode_ref_no_caps_declares_rgi(self):
        """Pentode with rgi but caps=None (KT120 case) → RGI must be declared."""
        ref = TubeRefParams(
            name="KT120", topology=TOPOLOGY_PENTODE,
            caps=None, rgi=1000,
        )
        sub = _generate_pentode_subcircuit(
            SubcircuitFile("KT120", "KT120", rms_error=5.0, max_error=10.0,
                           n_points=20, backend="scipy", ref=ref),
            KorenParams(mu=8.0, ex=1.35, kg1=890.0, kp=60.0, kvb=24.0, kg2=4500.0))
        assert "R1 G 5" in sub  # grid stopper referenced
        assert "RGI=1000" in sub  # ...and declared
        assert "C1 G K" not in sub  # no cap elements without caps
        if "{RGI}" in sub:
            assert "RGI=" in sub

    def test_triode_ref_no_source(self):
        """Neither a set nor capacitances: the header names no source."""
        ref = TubeRefParams(
            name="TEST", topology=TOPOLOGY_TRIODE,
            caps=None, rgi=0,
            source=None,
        )
        sub = _generate_triode_subcircuit(
            SubcircuitFile("T", "T", rms_error=1.0, max_error=2.0,
                           n_points=10, backend="scipy", ref=ref),
            KorenParams(mu=50.0, ex=1.3, kg1=500.0, kp=200.0, kvb=100.0))
        assert "Model of the reference" not in sub
        assert "Capacitances" not in sub
