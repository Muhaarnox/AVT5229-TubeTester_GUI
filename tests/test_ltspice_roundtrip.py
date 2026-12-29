"""LTspice round-trip validation tests.

Export Python model → .sub → LTspice batch → .raw → compare with Python Ia.

Requires LTspice installed at LTSPICE_EXE path.

Simulation tests are slow (~5s each) and require LTspice — they are
gated with @requires_ltspice. Generation-only tests (schematic text,
resistance/inductance parse helpers) run on machines without LTspice.
"""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from lm19.ltspice_raw import LTSPICE_EXE, parse_raw, get_variable
from lm19.dempwolf import fit_dempwolf
from lm19.reefman import fit_reefman
from lm19.spice_export import export_spice_from_model, fit_and_export_spice
from lm19.ltspice_asc import AmpSchematicParams, generate_amp_schematic, generate_test_schematic
from lm19.tube_sim import quick_triode, quick_pentode
from lm19.amplifier.constants import (
    CIRCUITS,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    CIRCUIT_CF,
)
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
)
from lm19.tube_model_base import (
    MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_KOREN,
    MODEL_TYPE_REEFMAN,
)

from tests._real_data import real_points

# LTspice-execution classes are gated on the installed binary.
# Generation-only classes (schematic text / parse helpers) run everywhere.
requires_ltspice = pytest.mark.skipif(
    not Path(LTSPICE_EXE).exists(),
    reason=f"LTspice not found at {LTSPICE_EXE}",
)

# ── Constants ────────────────────────────────────────────────────
LTSPICE_TIMEOUT_S = 30


def _run_ltspice(asc_path: str) -> str:
    """Run LTspice in batch mode, return .raw path."""
    result = subprocess.run(
        [LTSPICE_EXE, "-b", asc_path],
        capture_output=True, timeout=LTSPICE_TIMEOUT_S,
    )
    raw_path = str(Path(asc_path).with_suffix(".raw"))
    if not Path(raw_path).exists():
        log_path = str(Path(asc_path).with_suffix(".log"))
        log_text = Path(log_path).read_text(errors="replace") if Path(log_path).exists() else ""
        raise RuntimeError(f"LTspice produced no .raw file.\nLog:\n{log_text}")
    return raw_path


# ═══════════════════════════════════════════════════════════════════
#  The file against the model
# ═══════════════════════════════════════════════════════════════════

@pytest.mark.ltspice
@requires_ltspice
class TestPythonVsLTspice:
    """Compare Python model Ia with LTspice simulated Ia point-by-point."""

    @pytest.mark.parametrize("tube", ["12AU7", "12AX7", "6SN7"])
    def test_a_triode(self, tmp_path, tube):
        self._compare(tmp_path, tube, TOPOLOGY_TRIODE)

    @pytest.mark.parametrize("tube", ["EL84", "EL34"])
    def test_a_pentode(self, tmp_path, tube):
        self._compare(tmp_path, tube, TOPOLOGY_PENTODE, pentode=True, ug2=250.0)

    def test_the_file_of_a_dempwolf_triode_is_its_equation(self, tmp_path):
        """A measured triode whose cut-off widens with the anode voltage:
        the file is the model of the program, point by point. Compared with
        the currents alone (some current flows), a wrong equation passed."""
        pts = real_points("triode_6S19P_real.json")
        model = fit_dempwolf(pts, TOPOLOGY_TRIODE).model
        assert model.dempwolf.Kw * 100.0 > 1.0      # volts of width at 100 V
        sub_path = os.path.join(tmp_path, "6S19P.sub")
        export_spice_from_model(sub_path, model, tube_type="6S19P")
        self._compare_file(sub_path, "6S19P", pts, TOPOLOGY_TRIODE, model,
                           max_rms_pct=0.2)

    def _compare(self, tmp_path, tube_name, topology, max_rms_pct=5.0, pentode=False, ug2=0.0):
        """A fit to the points of a reference model against that model."""
        if pentode:
            model, pts = quick_pentode(tube_name)
        else:
            model, pts = quick_triode(tube_name)

        sub_path = os.path.join(tmp_path, f"{tube_name}.sub")
        fit_and_export_spice(
            sub_path, tube_name, pts,
            topology=topology, model_type=MODEL_TYPE_KOREN,
        )
        self._compare_file(sub_path, tube_name, pts, topology, model,
                           max_rms_pct, ug2)

    @staticmethod
    def _compare_file(sub_path, tube_name, pts, topology, model, max_rms_pct, ug2=0.0):
        """The currents LTspice reads off the file against those of
        ``model`` at the same voltages, as a share of the largest."""
        asc_path = generate_test_schematic(sub_path, tube_name, pts, topology)
        assert asc_path is not None
        raw_path = _run_ltspice(asc_path)
        result = parse_raw(raw_path)

        # Extract Ua and Ug1 from LTspice variables
        # V1 = Ua (sweep var, column 0), V2 = Ug1
        ua_spice = result["data"][:, 0]
        ug1_col = None
        ia_col = None
        for i, v in enumerate(result["variables"]):
            if v == "I(V1)":
                ia_col = i
            if v.startswith("V(") and "n002" in v.lower():
                ug1_col = i
        # Fallback: I(V2) for grid voltage, Ix(x1:a) for anode current
        if ia_col is None:
            for i, v in enumerate(result["variables"]):
                if "x1:a" in v.lower():
                    ia_col = i
        if ug1_col is None:
            # In nested sweep, Ug1 steps are in outer loop
            # Need to reconstruct from sweep params
            from lm19.ltspice_asc import _extract_sweep_params
            params = _extract_sweep_params(pts, topology)
            ug1_start = params["ug1_start"]
            ug1_stop = params["ug1_stop"]
            ug1_step = params["ug1_step"]
            ua_step = params["ua_step"]
            ua_max = params["ua_max"]
            n_ua = int(ua_max / ua_step) + 1
            # Reconstruct Ug1 for each point
            ug1_spice = np.repeat(
                np.arange(ug1_start, ug1_stop + ug1_step / 2, ug1_step),
                n_ua,
            )[:len(ua_spice)]

        assert ia_col is not None, f"No Ia column in {result['variables']}"

        ia_spice_a = result["data"][:, ia_col]
        # Anode current from Ix(x1:a) is positive when current flows in
        ia_spice_ma = np.abs(ia_spice_a) * 1000.0

        # Reconstruct Ug1 if not found directly
        if ug1_col is not None:
            ug1_spice = result["data"][:, ug1_col]
        # else already computed above

        # Compute Python model Ia at same (Ua, Ug1) points
        ia_python = np.array([
            model.ia(float(ua), float(ug1), ug2)
            for ua, ug1 in zip(ua_spice, ug1_spice)
        ])

        # Compare
        ia_range = max(ia_python.max(), ia_spice_ma.max())
        assert ia_range >= 0.1, (
            f"{tube_name}: the sweep reads no current to compare "
            f"({ia_range:.3f} mA at most)")

        diff = np.abs(ia_python - ia_spice_ma)
        rms = np.sqrt(np.mean(diff ** 2))
        rms_pct = rms / ia_range * 100.0
        max_err = diff.max()
        max_err_pct = max_err / ia_range * 100.0

        assert rms_pct < max_rms_pct, (
            f"{tube_name}: Python vs LTspice RMS={rms:.2f}mA ({rms_pct:.1f}%), "
            f"max={max_err:.2f}mA ({max_err_pct:.1f}%)"
        )


def _a_fitted_pentode_is_its_equation(tmp_path, tube_name, model_type, fit):
    """The file a pentode is exported to against the model the same fit gives
    the program: one equation written twice, so the currents part by the
    decimals of the file and the accuracy of LTspice, and no more."""
    _, pts = quick_pentode(tube_name)
    sub_path = os.path.join(tmp_path, f"{tube_name}.sub")
    fit_and_export_spice(sub_path, tube_name, pts,
                         topology=TOPOLOGY_PENTODE, model_type=model_type)
    TestPythonVsLTspice._compare_file(
        sub_path, tube_name, pts, TOPOLOGY_PENTODE,
        fit(pts, TOPOLOGY_PENTODE).model, max_rms_pct=0.2, ug2=pts[0]["ug2"])


@pytest.mark.ltspice
@requires_ltspice
class TestDempwolfRoundTrip:
    """Dempwolf pentode round-trip through LTspice (its triode —
    ``TestPythonVsLTspice``)."""

    def test_el84_dempwolf(self, tmp_path):
        _a_fitted_pentode_is_its_equation(
            tmp_path, "EL84", MODEL_TYPE_DEMPWOLF, fit_dempwolf)


@pytest.mark.ltspice
@requires_ltspice
class TestReefmanRoundTrip:
    """Reefman model round-trip (pentode only)."""

    @pytest.mark.parametrize("tube", ["EL84", "EL34"])
    def test_a_pentode_of_reefman(self, tmp_path, tube):
        _a_fitted_pentode_is_its_equation(
            tmp_path, tube, MODEL_TYPE_REEFMAN, fit_reefman)


@pytest.mark.ltspice
@requires_ltspice
class TestAmpSchematicRoundTrip:
    """Amplifier circuit templates produce valid simulations in LTspice."""

    EL84 = dict(ug2=300.0, ub=300.0)

    def _run_amp(self, tmp_path, tube, topology, circuit, *, file=None, **parts):
        """What LTspice gives for the exported schematic of a stage; ``file`` --
        what the subcircuit is written into, by default after its tube."""
        make = quick_pentode if topology == TOPOLOGY_PENTODE else quick_triode
        _model, points = make(tube)
        sub_path = str(tmp_path / f"{file or tube}.sub")
        fit_and_export_spice(sub_path, tube, points, topology=topology)
        asc_path = generate_amp_schematic(
            sub_path, tube, points, topology, AmpSchematicParams(circuit=circuit, **parts))
        assert asc_path is not None, f"Failed to generate {circuit} schematic"
        return parse_raw(_run_ltspice(asc_path))

    # the peak of the anode current: more than a cut-off tube takes, less
    # than the supply drives through the resistance in its way (with a
    # transformer -- than the tube gives at zero bias)
    @pytest.mark.parametrize("tube, topology, circuit, parts, low, high", [
        ("12AU7", TOPOLOGY_TRIODE, CIRCUIT_SE, dict(ra_ohm="47k", rk_ohm="1.5k"), 0.5, 6.0),
        ("12AU7", TOPOLOGY_TRIODE, CIRCUIT_CF, dict(rk_ohm="10k"), 1.0, 30.0),
        ("12AU7", TOPOLOGY_TRIODE, CIRCUIT_SE_XFMR, dict(ra_dc_ohm="50", rk_ohm="1k"), 6.0, 60.0),
        ("12AU7", TOPOLOGY_TRIODE, CIRCUIT_PP, dict(ra_aa_ohm="10k", rk_ohm="470"), 5.0, 60.0),
        ("EL84", TOPOLOGY_PENTODE, CIRCUIT_SE, dict(ra_ohm="5.6k", rk_ohm="150", **EL84), 5.0, 55.0),
        ("EL84", TOPOLOGY_PENTODE, CIRCUIT_CF, dict(rk_ohm="1k", **EL84), 5.0, 250.0),
        ("EL84", TOPOLOGY_PENTODE, CIRCUIT_SE_XFMR, dict(ra_dc_ohm="100", rk_ohm="150", **EL84),
         20.0, 250.0),
        ("EL84", TOPOLOGY_PENTODE, CIRCUIT_PP, dict(ra_aa_ohm="8k", rk_ohm="150", **EL84),
         20.0, 250.0)])
    def test_the_tubes_conduct(self, tmp_path, tube, topology, circuit, parts, low, high):
        result = self._run_amp(tmp_path, tube, topology, circuit, **parts)
        names = [name.lower() for name in result["variables"]]
        peaks = {name: max(abs(result["data"][:, i])) * 1000.0
                 for i, name in enumerate(names) if re.fullmatch(r"ix\(x\d:a\)", name)}
        # a pair has two tubes
        assert sorted(peaks) == ["ix(x1:a)", "ix(x2:a)"][:2 if circuit == CIRCUIT_PP else 1]
        assert all(low < peak < high for peak in peaks.values()), peaks

    def test_a_file_with_a_space_in_its_name_is_found(self, tmp_path):
        result = self._run_amp(tmp_path, "12AU7", TOPOLOGY_TRIODE, CIRCUIT_SE, file="12AU7 L1", ra_ohm="47k",
                               rk_ohm="1.5k")
        assert "ix(x1:a)" in [name.lower() for name in result["variables"]]


# ── SE-XFMR generation helpers (schematic text only, no LTspice run) ──

# L1/L2 emitted into the .asc are formatted with ≥3 significant digits,
# so 1% relative tolerance covers formatting round-off while still
# catching any formula error (wrong f_low, Ra, Rload → tens of %).
_L_VALUE_REL_TOL = 0.01

# Physically realistic 12AU7-like sweep grid: generate_amp_schematic only
# needs Ua/Ug1 ranges for the sweep directives — no fitted model required
_XFMR_SWEEP_POINTS = [
    {"ua": float(ua), "ug1": float(ug1), "ia": 1.0}
    for ua in range(0, 301, 50)
    for ug1 in range(-8, 1, 2)
]


def _generate_se_xfmr(tmpdir: str, **kwargs) -> str:
    """Generate SE transformer .asc via production generator, return its text."""
    sub_path = os.path.join(tmpdir, "12AU7.sub")
    # Generator only references the .sub by name (.include line) — a stub
    # keeps the test independent of scipy fitting and LTspice
    Path(sub_path).write_text("* stub subcircuit for schematic generation\n")
    asc_path = generate_amp_schematic(
        sub_path, "12AU7", _XFMR_SWEEP_POINTS, TOPOLOGY_TRIODE,
        AmpSchematicParams(circuit=CIRCUIT_SE_XFMR, **kwargs),
    )
    assert asc_path is not None, "generate_amp_schematic returned None"
    return Path(asc_path).read_text(encoding="utf-8")


def _component_value(asc_content: str, inst_name: str) -> str:
    """Extract the 'SYMATTR Value …' string of the component named inst_name."""
    lines = asc_content.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == f"SYMATTR InstName {inst_name}":
            for follower in lines[i + 1:]:
                if follower.startswith("SYMATTR Value"):
                    return follower[len("SYMATTR Value"):].strip()
                if follower.startswith("SYMBOL"):
                    break  # next component started — Value missing
            break
    raise AssertionError(f"Component {inst_name} has no Value in .asc:\n{asc_content}")


def _parse_inductance(s: str) -> float:
    """Parse inductor value string: '39.8' → 39.8 H, '63.66m' → 0.06366 H."""
    s = s.strip()
    if s.lower().endswith("m"):
        return float(s[:-1]) * 1e-3
    return float(s)


class TestTransformerParams:
    """Verify L_primary / L_secondary values in the GENERATED .asc
    (production code lm19/ltspice_asc.py), not local re-computation."""

    def test_l_primary_formula(self, tmp_path):
        """L1 in generated .asc = Ra / (2*pi*f_low)."""
        import math
        content = _generate_se_xfmr(tmp_path, ra_ohm="5k", f_low=20.0)
        l1 = _parse_inductance(_component_value(content, "L1"))
        # Ra=5k, f_low=20Hz → L1 = 5000 / (2*pi*20) ≈ 39.8 H
        expected_l1 = 5000.0 / (2 * math.pi * 20.0)
        assert l1 == pytest.approx(expected_l1, rel=_L_VALUE_REL_TOL)

    def test_l_secondary_from_turns_ratio(self, tmp_path):
        """L2 in generated .asc = L1 / n², where n² = Ra / Rload."""
        import math
        content = _generate_se_xfmr(
            tmp_path, ra_ohm="5k", r_load="8", f_low=20.0,
        )
        l1 = _parse_inductance(_component_value(content, "L1"))
        l2 = _parse_inductance(_component_value(content, "L2"))
        n_sq = 5000.0 / 8.0
        expected_l2 = 5000.0 / (2 * math.pi * 20.0) / n_sq  # ≈ 0.0637 H
        assert l2 == pytest.approx(expected_l2, rel=_L_VALUE_REL_TOL)
        # Consistency between the two emitted values (both carry round-off)
        assert l2 == pytest.approx(l1 / n_sq, rel=2 * _L_VALUE_REL_TOL)

    def test_different_rload_changes_l_secondary(self, tmp_path):
        """Lower Rload → higher turns ratio → smaller L2 in generated .asc."""
        content_4 = _generate_se_xfmr(tmp_path, ra_ohm="5k", r_load="4")
        content_16 = _generate_se_xfmr(tmp_path, ra_ohm="5k", r_load="16")
        l2_4ohm = _parse_inductance(_component_value(content_4, "L2"))
        l2_16ohm = _parse_inductance(_component_value(content_16, "L2"))
        assert l2_4ohm < l2_16ohm
        # L2 = L1·Rload/Ra ∝ Rload → 16Ω tap must give exactly 4× the 4Ω L2
        assert l2_16ohm / l2_4ohm == pytest.approx(
            16.0 / 4.0, rel=2 * _L_VALUE_REL_TOL,
        )

    def test_different_flow_changes_l_primary(self, tmp_path):
        """Lower f_low → larger L1 in generated .asc (L1 ∝ 1/f_low)."""
        content_20 = _generate_se_xfmr(tmp_path, ra_ohm="5k", f_low=20.0)
        content_50 = _generate_se_xfmr(tmp_path, ra_ohm="5k", f_low=50.0)
        l1_20hz = _parse_inductance(_component_value(content_20, "L1"))
        l1_50hz = _parse_inductance(_component_value(content_50, "L1"))
        assert l1_20hz > l1_50hz
        assert l1_20hz / l1_50hz == pytest.approx(
            50.0 / 20.0, rel=2 * _L_VALUE_REL_TOL,
        )

    def test_generate_xfmr_substitutes_rload(self, tmp_path):
        """Generated .asc should contain the specified Rload value."""
        _, pts = quick_triode("12AU7")
        sub_path = os.path.join(tmp_path, "12AU7.sub")
        fit_and_export_spice(sub_path, "12AU7", pts, topology=TOPOLOGY_TRIODE)
        asc_path = generate_amp_schematic(
            sub_path, "12AU7", pts, TOPOLOGY_TRIODE,
            AmpSchematicParams(circuit=CIRCUIT_SE_XFMR, ra_dc_ohm="50", r_load="16", f_low=30.0),
        )
        content = open(asc_path).read()
        # Bare '"16" in content' would match wire coordinates —
        # parse the actual Rload component value line instead
        assert _component_value(content, "Rload") == "16"
        assert "{r_load}" not in content  # no unsubstituted placeholders
        assert "{l_primary}" not in content
        assert "{l_secondary}" not in content

    def test_generate_xfmr_4ohm_vs_16ohm(self, tmp_path):
        """Different Rload should produce different L_secondary in .asc."""
        _, pts = quick_triode("12AU7")
        sub4 = os.path.join(tmp_path, "12AU7.sub")
        fit_and_export_spice(sub4, "12AU7", pts, topology=TOPOLOGY_TRIODE)
        asc_4 = generate_amp_schematic(
            sub4, "12AU7", pts, TOPOLOGY_TRIODE,
            AmpSchematicParams(circuit=CIRCUIT_SE_XFMR, r_load="4"),
        )
        content_4 = open(asc_4).read()
        sub16 = os.path.join(tmp_path, "12AU7.sub")
        fit_and_export_spice(sub16, "12AU7", pts, topology=TOPOLOGY_TRIODE)
        asc_16 = generate_amp_schematic(
            sub16, "12AU7", pts, TOPOLOGY_TRIODE,
            AmpSchematicParams(circuit=CIRCUIT_SE_XFMR, r_load="16"),
        )
        content_16 = open(asc_16).read()
        # Rload component value must reflect the requested load
        assert _component_value(content_4, "Rload") == "4"
        assert _component_value(content_16, "Rload") == "16"
        # Reflected-impedance-dependent value: L2 = L1·Rload/Ra ∝ Rload,
        # so 16Ω must give 4× the 4Ω L2 ('content_4 != content_16' was
        # already guaranteed by the Rload text alone)
        l2_4ohm = _parse_inductance(_component_value(content_4, "L2"))
        l2_16ohm = _parse_inductance(_component_value(content_16, "L2"))
        assert l2_4ohm < l2_16ohm
        assert l2_16ohm / l2_4ohm == pytest.approx(
            16.0 / 4.0, rel=2 * _L_VALUE_REL_TOL,
        )


class TestAscPlaceholders:
    """All placeholders must be substituted — no {xxx} remnants."""

    @pytest.fixture(scope="class", params=[
        ("12AU7", TOPOLOGY_TRIODE, quick_triode), ("EL84", TOPOLOGY_PENTODE, quick_pentode)],
        ids=["12AU7", "EL84"])
    def exported(self, request, tmp_path_factory):
        """A tube written as a subcircuit: its name, kind, points and file."""
        name, topology, make = request.param
        _, points = make(name)
        sub = tmp_path_factory.mktemp(name) / f"{name}.sub"
        fit_and_export_spice(str(sub), name, points, topology=topology)
        return name, topology, points, str(sub)

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_a_schematic_is_filled_in_and_takes_its_tube(self, exported, circuit):
        name, topology, points, sub = exported
        asc = generate_amp_schematic(sub, name, points, topology, AmpSchematicParams(circuit=circuit))
        content = Path(asc).read_text(encoding="utf-8")
        assert re.findall(r"\{[a-z_0-9]+\}", content) == []
        assert f'.include "{name}.sub"' in content

    def test_asc_contains_component_values(self, tmp_path):
        """Specified Ra and Rk should appear in the generated .asc."""
        _, pts = quick_triode("12AU7")
        sub_path = os.path.join(tmp_path, "12AU7.sub")
        fit_and_export_spice(sub_path, "12AU7", pts, topology=TOPOLOGY_TRIODE)
        asc = generate_amp_schematic(
            sub_path, "12AU7", pts, TOPOLOGY_TRIODE,
            AmpSchematicParams(circuit=CIRCUIT_SE, ra_ohm="100k", rk_ohm="2.2k"),
        )
        content = open(asc).read()
        assert "100k" in content
        assert "2.2k" in content


@pytest.mark.ltspice
@requires_ltspice
class TestRawParser:
    """Verify .raw parser on a known simple circuit."""

    def test_resistor_dc_sweep(self, tmp_path):
        """1kΩ resistor: V sweep 0-10V → I should be V/1000 A."""
        asc_path = os.path.join(tmp_path, "resistor_test.asc")
        with open(asc_path, "w") as f:
            f.write(
                "Version 4\n"
                "SHEET 1 880 680\n"
                "WIRE 300 100 200 100\n"
                "WIRE 300 200 300 100\n"
                "WIRE 200 200 200 100\n"
                "FLAG 300 200 0\n"
                "FLAG 200 200 0\n"
                "SYMBOL voltage 200 100 R0\n"
                "SYMATTR InstName V1\n"
                "SYMATTR Value 5\n"
                "SYMBOL res 284 100 R0\n"
                "SYMATTR InstName R1\n"
                "SYMATTR Value 1k\n"
                "TEXT 50 300 Left 2 !.dc V1 0 10 1\n"
            )
        raw_path = _run_ltspice(asc_path)
        result = parse_raw(raw_path)

        assert result["n_points"] == 11
        v1 = result["data"][:, 0]  # sweep variable
        # Find I(R1)
        i_r1 = get_variable(result, "I(R1)")
        # V/R = I: at 5V, I should be 5mA
        expected_ma = v1  # V / 1kΩ = mA
        actual_ma = i_r1 * 1000
        np.testing.assert_allclose(actual_ma, expected_ma, atol=0.01)
