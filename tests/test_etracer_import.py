"""Unit tests for lm19.etracer_import module."""

import os
from pathlib import Path
from typing import Callable
from unittest import mock

import pytest

from lm19.etracer_import import (
    parse_etracer_csv,
    detect_topology,
    etracer_to_lm19_points,
    guess_meta_from_etracer,
    extract_heater_from_etd,
)
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED

# ── Paths to real sample files ──
_SAMPLES_DIR = os.path.join(
    os.path.dirname(__file__),
    "spice_test_data", "raw", "etracer_samples",
)


def _sample(name: str) -> str:
    return os.path.join(_SAMPLES_DIR, name)


_SAMPLES = sorted(name for name in os.listdir(_SAMPLES_DIR) if name.endswith(".csv"))


# ── Synthetic test data ──

TRIODE_CSV = """\
# ETRACER_CSV_FORMAT_VERSION:2.0
# Each curve-set contains 6 rows: [HV1_V HV1_I HV2_V HV2_I NEGV SWEEP_SOURCE]
# SWEEP_SOURCE types: 0:NONE 1:NEGV 2:HV2
# Each row starts with a curve-set sequential number starting from 0 followed by data pts.
# ETD_FILE:test/triode.etd
# NEGV:ON NEGV_SWEEP:ON NEGV_SETTING: [0.0:10.0:5.0]
# HV2:OFF HV2_LINK:OFF HV2_SETTING:[0.0:0.0:0.0]
0,50.0,100.0,150.0,nan
0,1.5,5.0,10.0,nan
0,0.5,0.5,0.5,nan
0,0.01,0.01,0.01,nan
0,-0.00,-0.00,-0.00,nan
0,1.00,1.00,1.00,nan
1,50.0,100.0,150.0,200.0,nan
1,0.5,2.0,5.0,9.0,nan
1,0.5,0.5,0.5,0.5,nan
1,0.01,0.01,0.01,0.01,nan
1,-5.00,-5.00,-5.00,-5.00,nan
1,1.00,1.00,1.00,1.00,nan
"""

TRIODE_CONNECTED_CSV = """\
# ETRACER_CSV_FORMAT_VERSION:2.0
# Each curve-set contains 6 rows: [HV1_V HV1_I HV2_V HV2_I NEGV SWEEP_SOURCE]
# SWEEP_SOURCE types: 0:NONE 1:NEGV 2:HV2
# ETD_FILE:test/pentode_triode.etd
# NEGV:ON NEGV_SWEEP:ON NEGV_SETTING: [0.0:10.0:5.0]
# HV2:ON HV2_LINK:ON HV2_SETTING:[0.0:0.0:0.0]
0,50.0,100.0,150.0,nan
0,10.0,30.0,60.0,nan
0,50.5,100.3,150.2,nan
0,1.5,3.0,5.0,nan
0,-0.00,-0.00,-0.00,nan
0,1.00,1.00,1.00,nan
"""

PENTODE_CSV = """\
# ETRACER_CSV_FORMAT_VERSION:2.0
# Each curve-set contains 6 rows: [HV1_V HV1_I HV2_V HV2_I NEGV SWEEP_SOURCE]
# SWEEP_SOURCE types: 0:NONE 1:NEGV 2:HV2
# ETD_FILE:test/pentode.etd
# NEGV:ON NEGV_SWEEP:OFF NEGV_SETTING: [0.0:0.0:0.0]
# HV2:ON HV2_LINK:OFF HV2_SETTING:[100.0:300.0:100.0]
0,50.0,100.0,150.0,nan
0,5.0,12.0,18.0,nan
0,250.0,250.0,250.0,nan
0,1.0,2.5,3.5,nan
0,-10.00,-10.00,-10.00,nan
0,2.00,2.00,2.00,nan
1,50.0,100.0,150.0,nan
1,3.0,8.0,14.0,nan
1,200.0,200.0,200.0,nan
1,0.8,1.8,3.0,nan
1,-10.00,-10.00,-10.00,nan
1,2.00,2.00,2.00,nan
"""

# Fixed-screen pentode: HV2 on, not linked, NOT swept (SWEEP_SOURCE=1=NEGV).
# detect_topology() still returns "pentode"; the screen Ug2/Ig2 must be kept.
PENTODE_FIXED_SCREEN_CSV = """\
# ETRACER_CSV_FORMAT_VERSION:2.0
# Each curve-set contains 6 rows: [HV1_V HV1_I HV2_V HV2_I NEGV SWEEP_SOURCE]
# SWEEP_SOURCE types: 0:NONE 1:NEGV 2:HV2
# ETD_FILE:test/pentode_fixed.etd
# NEGV:ON NEGV_SWEEP:ON NEGV_SETTING: [-10.0:-6.0:2.0]
# HV2:ON HV2_LINK:OFF HV2_SETTING:[250.0:250.0:0.0]
0,250.0,250.0,250.0,nan
0,5.0,8.0,12.0,nan
0,250.0,250.0,250.0,nan
0,1.0,2.5,3.5,nan
0,-10.00,-8.00,-6.00,nan
0,1.00,1.00,1.00,nan
"""


class TestParseEtracerCsv:
    """Tests for parse_etracer_csv() on synthetic data."""

    def test_parse_triode(self, written: Callable[..., str]) -> None:
        path = written(TRIODE_CSV, ".csv")
        result = parse_etracer_csv(path)

        assert result["version"] == "2.0"
        assert not result["hv2_on"]
        assert not result["hv2_link"]
        assert result["negv_setting"] == (0.0, 10.0, 5.0)
        assert len(result["curves"]) == 2

        c0 = result["curves"][0]
        assert c0["curve_idx"] == 0
        assert len(c0["hv1_v"]) == 3  # nan stripped
        assert c0["hv1_v"][1] == pytest.approx(100.0)
        assert c0["hv1_i"][1] == pytest.approx(5.0)
        assert c0["sweep_src"] == pytest.approx(1.0)

        c1 = result["curves"][1]
        assert len(c1["hv1_v"]) == 4
        assert c1["negv"][0] == pytest.approx(-5.0)

    def test_parse_triode_connected(self, written: Callable[..., str]) -> None:
        path = written(TRIODE_CONNECTED_CSV, ".csv")
        result = parse_etracer_csv(path)

        assert result["hv2_on"]
        assert result["hv2_link"]
        assert len(result["curves"]) == 1
        c = result["curves"][0]
        # HV2 linked: HV2_V should track HV1_V
        assert c["hv2_v"][0] == pytest.approx(50.5, abs=0.05)
        assert c["hv2_v"][1] == pytest.approx(100.3, abs=0.05)

    def test_parse_pentode(self, written: Callable[..., str]) -> None:
        path = written(PENTODE_CSV, ".csv")
        result = parse_etracer_csv(path)

        assert result["hv2_on"]
        assert not result["hv2_link"]
        assert len(result["curves"]) == 2
        c0 = result["curves"][0]
        assert c0["sweep_src"] == pytest.approx(2.0)
        assert c0["hv2_v"][0] == pytest.approx(250.0)

    def test_empty_file_raises(self, written: Callable[..., str]) -> None:
        path = written("# just a comment\n", ".csv")
        with pytest.raises(ValueError):
            parse_etracer_csv(path)

    @pytest.mark.parametrize("cell", ["INF", "1e400", "-inf", "???"])
    def test_a_cell_that_is_no_figure_takes_its_point_out(self, written: Callable[..., str], cell: str) -> None:
        """An infinite current was drawn and saved, and the file was not read
        again after the program was closed."""
        whole = parse_etracer_csv(written(TRIODE_CSV, ".csv"))["curves"][0]
        spoiled = TRIODE_CSV.replace("0,1.5,5.0,10.0,nan", f"0,1.5,{cell},10.0,nan")
        broken = parse_etracer_csv(written(spoiled, ".csv"))["curves"][0]
        assert whole["hv1_i"] == [1.5, 5.0, 10.0]
        assert (broken["hv1_v"], broken["hv1_i"]) == ([50.0, 150.0], [1.5, 10.0])

    def test_incomplete_curve_skipped(self, written: Callable[..., str]) -> None:
        """A curve-set with fewer than 6 rows should be skipped."""
        csv = TRIODE_CSV + "99,1.0,2.0,nan\n99,0.5,1.0,nan\n"
        path = written(csv, ".csv")
        result = parse_etracer_csv(path)
        # Only the 2 complete curves from TRIODE_CSV
        assert len(result["curves"]) == 2


class TestDetectTopology:
    def test_triode(self) -> None:
        parsed = {"hv2_on": False, "hv2_link": False, "curves": []}
        assert detect_topology(parsed) == TOPOLOGY_TRIODE

    def test_triode_connected(self) -> None:
        parsed = {"hv2_on": True, "hv2_link": True, "curves": []}
        assert detect_topology(parsed) == TOPOLOGY_TRIODE_CONNECTED

    def test_pentode_by_sweep(self) -> None:
        parsed = {"hv2_on": True, "hv2_link": False,
                  "curves": [{"sweep_src": 2.0}]}
        assert detect_topology(parsed) == TOPOLOGY_PENTODE

    def test_pentode_fixed_screen(self) -> None:
        parsed = {"hv2_on": True, "hv2_link": False,
                  "curves": [{"sweep_src": 1.0}]}
        assert detect_topology(parsed) == TOPOLOGY_PENTODE


class TestEtracerToLm19Points:
    """Tests for etracer_to_lm19_points() on synthetic data."""

    def test_triode_points(self, written: Callable[..., str]) -> None:
        path = written(TRIODE_CSV, ".csv")
        parsed = parse_etracer_csv(path)

        points = etracer_to_lm19_points(parsed, vh=5.0)
        # 3 + 4 = 7 points
        assert len(points) == 7
        p0 = points[0]
        assert p0["ua"] == pytest.approx(50.0)
        assert p0["ug1"] == pytest.approx(0.0)
        assert p0["ia"] == pytest.approx(1.5)
        assert p0["uh"] == pytest.approx(5.0)
        # a triode has no screen, and the file holds no heater current
        for key in ("ug2", "ig2", "ih"):
            assert key not in p0

        # Curve 1 has Ug1 = -5V
        p3 = points[3]
        assert p3["ug1"] == pytest.approx(-5.0)

    def test_a_grid_at_nought_has_no_minus(self, written: Callable[..., str]) -> None:
        at_nought = [p["ug1"] for p in etracer_to_lm19_points(parse_etracer_csv(written(TRIODE_CSV))) if not p["ug1"]]
        assert at_nought and {str(ug1) for ug1 in at_nought} == {"0.0"}

    def test_triode_connected_points(self, written: Callable[..., str]) -> None:
        path = written(TRIODE_CONNECTED_CSV, ".csv")
        parsed = parse_etracer_csv(path)

        points = etracer_to_lm19_points(parsed)
        assert len(points) == 3
        # Ug2 should track Ua (HV2 linked)
        assert points[0]["ug2"] == pytest.approx(50.5, abs=0.05)
        assert points[0]["ig2"] == pytest.approx(1.5)

    def test_pentode_points(self, written: Callable[..., str]) -> None:
        path = written(PENTODE_CSV, ".csv")
        parsed = parse_etracer_csv(path)

        points = etracer_to_lm19_points(parsed)
        assert len(points) == 6
        # Pentode: Ug2 from HV2_V, Ug1 from NEGV
        p0 = points[0]
        assert p0["ug1"] == pytest.approx(-10.0)
        assert p0["ug2"] == pytest.approx(250.0)
        assert p0["ig2"] == pytest.approx(1.0)
        assert p0["ia"] == pytest.approx(5.0)

    def test_pentode_fixed_screen_keeps_screen(self, written: Callable[..., str]) -> None:
        """Fixed-screen pentode (HV2 on, not swept) must retain Ug2/Ig2.

        Before the fix the non-HV2-sweep branch zeroed Ug2/Ig2 for any topology
        other than triode_connected — discarding the recorded screen data.
        """
        path = written(PENTODE_FIXED_SCREEN_CSV, ".csv")
        parsed = parse_etracer_csv(path)

        assert detect_topology(parsed) == TOPOLOGY_PENTODE
        assert parsed["curves"][0]["sweep_src"] == 1.0       # the grid

        points = etracer_to_lm19_points(parsed)
        assert len(points) == 3
        # Screen voltage/current preserved, not zeroed.
        assert points[0]["ug2"] == pytest.approx(250.0)
        assert points[0]["ig2"] == pytest.approx(1.0)
        assert points[0]["ug1"] == pytest.approx(-10.0)
        assert all(p["ug2"] == 250.0 for p in points)
        assert any(p["ig2"] > 0 for p in points)

    def test_every_point_carries_what_was_read_and_no_more(self, written: Callable[..., str]) -> None:
        """The readings of a point always; of a triode no screen, of a file
        without a heater voltage given no heater."""
        path = written(TRIODE_CSV, ".csv")
        parsed = parse_etracer_csv(path)

        for p in etracer_to_lm19_points(parsed):
            assert sorted(p) == ["ia", "ua", "ug1"], p

    def test_ia_positive_for_valid_points(self, written: Callable[..., str]) -> None:
        """Physical sanity: Ia should be non-negative."""
        path = written(TRIODE_CSV, ".csv")
        parsed = parse_etracer_csv(path)

        for p in etracer_to_lm19_points(parsed):
            assert p["ia"] >= 0.0, f"Negative Ia: {p}"


class TestGuessMetaFromEtracer:
    def test_triode_meta(self, written: Callable[..., str]) -> None:
        path = written(TRIODE_CSV, ".csv")
        parsed = parse_etracer_csv(path)
        meta = guess_meta_from_etracer(path, parsed)
        assert meta["topology"] == TOPOLOGY_TRIODE

    def test_etd_file_extraction(self) -> None:
        parsed = {
            "etd_file": "D:/Audio/eTracer/tubecfg/EL34_Quintet_triode.etd",
            "hv2_on": True, "hv2_link": True, "curves": [],
        }
        # a file name the importer cannot use (it holds a space): what is
        # known comes from the .etd the file names
        meta = guess_meta_from_etracer("/fake/my scan.csv", parsed)
        assert meta["tube_type"] == "EL34"
        assert meta["topology"] == TOPOLOGY_TRIODE_CONNECTED


class TestExtractHeaterFromEtd:
    """Tests for extract_heater_from_etd()."""

    def test_finds_companion_etd(self, tmp_path: Path) -> None:
        """When .etd file exists next to CSV, extract HEATER_V."""
        (tmp_path / "test.csv").write_text("dummy", encoding="utf-8")
        (tmp_path / "test.etd").write_text("[HEATER]\nHEATER_V = 6.3\nHEATER_I = 0.3\n",
                                           encoding="utf-8")
        vh = extract_heater_from_etd(str(tmp_path / "test.csv"), "C:/fake/path/test.etd")
        assert vh == pytest.approx(6.3)

    def test_one_that_cannot_be_read_is_logged(
            self, tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
        """The dialog opens with no heater voltage in it: why, the log says."""
        etd = tmp_path / "test.etd"
        etd.write_text("HEATER_V = 6.3.1\n", encoding="utf-8")
        assert extract_heater_from_etd(str(tmp_path / "test.csv"), "test.etd") is None
        monkeypatch.setattr(Path, "read_bytes", mock.Mock(side_effect=PermissionError("in use")))
        assert extract_heater_from_etd(str(tmp_path / "test.csv"), "test.etd") is None
        said = [one.getMessage() for one in caplog.records if one.levelname == "WARNING"]
        assert len(said) == 2 and all(str(etd) in one for one in said) and "in use" in said[1]

    def test_returns_none_when_no_etd(self, written: Callable[..., str]) -> None:
        path = written(TRIODE_CSV, ".csv")
        vh = extract_heater_from_etd(path, "nonexistent.etd")
        assert vh is None

    def test_returns_none_for_empty_filename(self) -> None:
        assert extract_heater_from_etd("/fake/path.csv", "") is None

    def test_real_etd_10Y(self) -> None:
        """Real ETD file should return correct heater voltage."""
        csv_path = _sample("10Y.csv")
        # The ETD_FILE header points to 10Y_VT25.etd which exists in samples
        vh = extract_heater_from_etd(csv_path, "10Y_VT25.etd")
        assert vh == pytest.approx(7.5)


# ── Tests on real sample files ──

class TestRealEtracerFiles:
    """Integration tests using real eTracer CSV samples from vt52.com."""

    def test_10Y_triode(self) -> None:
        path = _sample("10Y.csv")
        parsed = parse_etracer_csv(path)
        assert parsed["version"] == "2.0"
        assert not parsed["hv2_on"]
        assert detect_topology(parsed) == TOPOLOGY_TRIODE
        assert len(parsed["curves"]) > 3

        points = etracer_to_lm19_points(parsed, vh=7.5)
        assert len(points) > 20
        # Physical sanity: all Ia >= 0
        for p in points:
            assert p["ia"] >= 0.0
        # the curve at Ug1=0, and its last point as the file has it
        curve0_pts = [p for p in points if abs(p["ug1"]) < 0.1]
        assert len(curve0_pts) == 27
        assert (curve0_pts[-1]["ua"], curve0_pts[-1]["ia"]) == (387.92, 77.78)

    def test_D3a_triode(self) -> None:
        path = _sample("D3a.csv")
        parsed = parse_etracer_csv(path)
        assert detect_topology(parsed) == TOPOLOGY_TRIODE

        points = etracer_to_lm19_points(parsed)
        assert len(points) > 50
        # D3a has small grid steps (0.5V) — many curves expected
        assert len(parsed["curves"]) > 8

    def test_EL34_triode_connected(self) -> None:
        path = _sample("EL34_triode.csv")
        parsed = parse_etracer_csv(path)
        assert parsed["hv2_on"]
        assert parsed["hv2_link"]
        assert detect_topology(parsed) == TOPOLOGY_TRIODE_CONNECTED

        points = etracer_to_lm19_points(parsed)
        assert len(points) > 30
        # the screen goes with the anode all the way up, within a few volts
        assert max(abs(p["ug2"] - p["ua"]) for p in points) < 5.0
        assert max(p["ua"] for p in points) > 300.0

    def test_KT66_triode_connected(self) -> None:
        path = _sample("KT66.csv")
        parsed = parse_etracer_csv(path)
        assert detect_topology(parsed) == TOPOLOGY_TRIODE_CONNECTED

        points = etracer_to_lm19_points(parsed)
        assert len(points) > 20

    def test_meta_guess_10Y(self) -> None:
        path = _sample("10Y.csv")
        parsed = parse_etracer_csv(path)
        meta = guess_meta_from_etracer(path, parsed)
        assert meta["tube_type"] == "10Y"
        assert meta["topology"] == TOPOLOGY_TRIODE

    def test_meta_guess_EL34(self) -> None:
        path = _sample("EL34_triode.csv")
        parsed = parse_etracer_csv(path)
        meta = guess_meta_from_etracer(path, parsed)
        # Should strip _triode suffix
        assert meta["tube_type"] == "EL34"

    @pytest.mark.parametrize("name", _SAMPLES)
    def test_all_samples_parse_without_error(self, name: str) -> None:
        parsed = parse_etracer_csv(_sample(name))
        assert parsed["curves"]
        assert etracer_to_lm19_points(parsed)
