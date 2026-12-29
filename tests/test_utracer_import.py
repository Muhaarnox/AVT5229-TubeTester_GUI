"""Unit tests for lm19.utracer_import module."""


import pytest

from lm19.utracer_import import parse_utd, utd_to_lm19_points, guess_meta_from_filename
from lm19.utracer_export import UTD_OUTPUT


# ======================================================================
# Sample .utd content strings
# ======================================================================

TRANSFER_SINGLE_VA = """\
Vg (V) Ia (mA) 
 Va = 325 V 
-50 4.626 
-46 5.495 
-42 6.669 
-38 8.23 
-34 10.291 
-30 12.992 
"""

TRANSFER_MULTI_VA = """\
Vg (V) Ia (mA) 
 Va = 100 V  Va = 200 V  Va = 300 V
-10 0.12  0.45  0.89
-8  0.23  0.67  1.23
-6  0.45  1.12  2.01
"""

OUTPUT_TRIODE = """\
Va (V) Ia (mA) 
 Vg = -4 V  Vg = -3 V  Vg = -2 V  Vg = -1 V  Vg = 0 V
5.2 0.00 0.01 0.05 0.15 0.35
25.4 0.08 0.22 0.52 1.05 1.82
50.3 0.25 0.55 1.12 2.05 3.25
"""

OUTPUT_PENTODE = """\
Va (V) Ia (mA) Is (mA) 
 Vg = -4 V  Vg = -4 V  Vg = -3 V  Vg = -3 V  Vg = -2 V  Vg = -2 V
5.0 0.05 0.02 0.12 0.04 0.25 0.08
25.0 0.45 0.08 0.89 0.15 1.56 0.25
50.0 0.82 0.12 1.55 0.22 2.65 0.38
"""


class TestParseUtdTransfer:
    """Parsing transfer curves (Vg on X)."""

    def test_single_va(self, written):
        path = written(TRANSFER_SINGLE_VA, ".utd")
        result = parse_utd(path)

        assert result["format"] == "transfer"
        assert result["x_name"] == "Vg"
        assert result["step_name"] == "Va"
        assert not result["has_is"]
        assert result["is_matrix"] is None
        assert result["step_values"] == [325.0]
        assert len(result["x_values"]) == 6
        assert result["x_values"][0] == pytest.approx(-50.0)
        assert result["ia_matrix"][0][0] == pytest.approx(4.626)
        assert result["ia_matrix"][5][0] == pytest.approx(12.992)

    def test_multi_va(self, written):
        path = written(TRANSFER_MULTI_VA, ".utd")
        result = parse_utd(path)

        assert result["format"] == "transfer"
        assert result["step_values"] == [100.0, 200.0, 300.0]
        assert len(result["x_values"]) == 3
        # Row 0 (Vg=-10): Ia at Va=100 -> 0.12, Va=200 -> 0.45, Va=300 -> 0.89
        assert result["ia_matrix"][0][0] == pytest.approx(0.12)
        assert result["ia_matrix"][0][1] == pytest.approx(0.45)
        assert result["ia_matrix"][0][2] == pytest.approx(0.89)


class TestParseUtdOutput:
    """Parsing output curves (Va on X), triode (Ia only)."""

    def test_triode(self, written):
        path = written(OUTPUT_TRIODE, ".utd")
        result = parse_utd(path)

        assert result["format"] == UTD_OUTPUT
        assert result["x_name"] == "Va"
        assert result["step_name"] == "Vg"
        assert not result["has_is"]
        assert result["step_values"] == [-4.0, -3.0, -2.0, -1.0, 0.0]
        assert len(result["x_values"]) == 3
        assert result["x_values"][0] == pytest.approx(5.2)
        # Row 0 (Va=5.2): Ia at Vg=-4 -> 0.00, Vg=0 -> 0.35
        assert result["ia_matrix"][0][0] == pytest.approx(0.0)
        assert result["ia_matrix"][0][4] == pytest.approx(0.35)


class TestParseUtdPentode:
    """Parsing output curves with Ia + Is (pentode)."""

    def test_pentode(self, written):
        path = written(OUTPUT_PENTODE, ".utd")
        result = parse_utd(path)

        assert result["format"] == UTD_OUTPUT
        assert result["has_is"]
        assert result["step_values"] == [-4.0, -3.0, -2.0]
        assert result["is_matrix"] is not None
        # Row 0 (Va=5.0): Ia at Vg=-4 -> 0.05, Is at Vg=-4 -> 0.02
        assert result["ia_matrix"][0][0] == pytest.approx(0.05)
        assert result["is_matrix"][0][0] == pytest.approx(0.02)
        # Row 2 (Va=50.0): Ia at Vg=-2 -> 2.65, Is at Vg=-2 -> 0.38
        assert result["ia_matrix"][2][2] == pytest.approx(2.65)
        assert result["is_matrix"][2][2] == pytest.approx(0.38)


class TestUtdToLm19Points:
    """Conversion of parsed data to LM19 point format."""

    def test_transfer_to_points(self, written):
        path = written(TRANSFER_SINGLE_VA, ".utd")
        parsed = parse_utd(path)

        points = utd_to_lm19_points(parsed, vs=250.0, vh=6.3)
        assert len(points) == 6  # 6 Vg × 1 Va

        p0 = points[0]
        assert p0["ua"] == pytest.approx(325.0)  # Va is stepping
        assert p0["ug1"] == pytest.approx(-50.0)  # Vg is running
        assert p0["ug2"] == pytest.approx(250.0)  # user-supplied Vs
        assert p0["ia"] == pytest.approx(4.626)
        assert p0["uh"] == pytest.approx(6.3)
        # a file without the screen current, and none of the heater
        assert "ig2" not in p0
        assert "ih" not in p0

    @pytest.mark.smoke
    @pytest.mark.smoke_data
    def test_output_to_points(self, written):
        path = written(OUTPUT_TRIODE, ".utd")
        parsed = parse_utd(path)

        points = utd_to_lm19_points(parsed, vs=0.0, vh=12.6)
        # 3 Va values × 5 Vg values = 15 points
        assert len(points) == 15

        p0 = points[0]
        assert p0["ua"] == pytest.approx(5.2)  # Va is running
        assert p0["ug1"] == pytest.approx(-4.0)  # Vg is stepping
        assert p0["uh"] == pytest.approx(12.6)

    def test_pentode_ig2(self, written):
        path = written(OUTPUT_PENTODE, ".utd")
        parsed = parse_utd(path)

        points = utd_to_lm19_points(parsed, vs=200.0, vh=6.3)
        # 3 Va × 3 Vg = 9 points
        assert len(points) == 9
        # First point: Vg=-4, Va=5.0
        assert points[0]["ig2"] == pytest.approx(0.02)
        assert points[0]["ug2"] == pytest.approx(200.0)


class TestGuessMetaFromFilename:
    """Extraction of metadata from filename."""

    def test_tube_with_vs(self):
        meta = guess_meta_from_filename("EL84_250.utd")
        assert meta["tube_type"] == "EL84"
        assert meta["vs"] == pytest.approx(250.0)
        assert meta["lamp_id"] == "EL84_250"

    def test_tube_no_vs(self):
        # (a year, a number of the tube: no screen stands at it)
        assert guess_meta_from_filename("KT88_2000.utd") == {"lamp_id": "KT88_2000", "tube_type": "KT88_2000"}
        meta = guess_meta_from_filename("ECC81.utd")
        assert meta["tube_type"] == "ECC81"
        assert "vs" not in meta

    def test_full_path(self):
        meta = guess_meta_from_filename("/data/tubes/pf86_200.utd")
        assert meta["tube_type"] == "pf86"
        assert meta["vs"] == pytest.approx(200.0)

    def test_numeric_only_name(self):
        meta = guess_meta_from_filename("42.utd")
        assert meta["tube_type"] == "42"
        assert meta["lamp_id"] == "42"


class TestEdgeCases:
    """Edge cases and error handling."""

    def test_empty_file(self, written):
        path = written("", ".utd")
        with pytest.raises(ValueError):
            parse_utd(path)

    def test_too_short(self, written):
        path = written("Va (V) Ia (mA)\n", ".utd")
        with pytest.raises(ValueError):
            parse_utd(path)

    def test_trailing_spaces(self, written):
        content = "Vg (V) Ia (mA)   \n Va = 100 V   \n-5 1.23   \n-3 2.45   \n"
        path = written(content, ".utd")
        result = parse_utd(path)
        assert len(result["x_values"]) == 2

    def test_empty_trailing_lines(self, written):
        content = TRANSFER_SINGLE_VA + "\n\n\n"
        path = written(content, ".utd")
        result = parse_utd(path)
        assert len(result["x_values"]) == 6
