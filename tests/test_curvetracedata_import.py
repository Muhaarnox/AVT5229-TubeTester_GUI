"""Unit tests for lm19.curvetracedata_import module."""


import pytest

from lm19.curvetracedata_import import (
    parse_curvetracedata_dat,
    dat_to_lm19_points,
    guess_meta_from_dat_filename,
)


SAMPLE_DAT = """\
% * Sample: PCC88_5_Vh=6.3V
% * Date / time: 2025-01-29 22:34:13.446470
% Column 1:  PSU1 nominal voltage setting (V)
% Column 2:  PSU1 nominal current setting (A)
% Column 3:  PSU1 voltage measurement (V)
% Column 4:  PSU1 current measurement (I)
% Column 5:  PSU1 limiter flag
% Column 6:  PSU2 nominal voltage setting (V)
% Column 7:  PSU2 nominal current setting (A)
% Column 8:  PSU2 voltage measurement (V)
% Column 9:  PSU2 current measurement (I)
% Column 10: PSU2 limiter flag
0.00 0.02500 0.1 0.00007 0 -0.000 -1.000 -0.153 -0.000 0 NA
5.00 0.02500 5.1 0.00063 0 -0.000 -1.000 -0.130 -0.000 0 NA
10.00 0.02500 10.1 0.00158 0 -0.000 -1.000 -0.101 -0.000 0 NA
65.00 0.02500 59.3 0.02001 1 -0.000 -1.000 -0.000 -0.000 0 NA
"""


class TestParseCurveTraceData:
    def test_parse_dat(self, written):
        path = written(SAMPLE_DAT, ".dat")
        result = parse_curvetracedata_dat(path)

        assert result["sample_name"] == "PCC88_5_Vh=6.3V"
        assert result["date_str"].startswith("2025-01-29")
        # limiter=1 row should be skipped
        assert len(result["points"]) == 3
        assert result["points"][0]["ua"] == pytest.approx(0.1)
        assert result["points"][1]["ua"] == pytest.approx(5.1)
        assert result["points"][2]["ug1"] == pytest.approx(-0.101)

    def test_parse_empty_raises(self, written):
        path = written("% no data\n", ".dat")
        with pytest.raises(ValueError):
            parse_curvetracedata_dat(path)

    def test_duplicate_ua_ug1_rows_are_deduplicated(self, written):
        content = """\
% * Sample: EL34_1
10.00 0.02500 10.1 0.00158 0 -0.000 -1.000 -1.500 -0.000 0 NA
10.00 0.02500 10.1 0.00160 0 -0.000 -1.000 -1.500 -0.000 0 NA
"""
        path = written(content, ".dat")
        result = parse_curvetracedata_dat(path)
        assert len(result["points"]) == 1


class TestDatToLm19Points:
    @pytest.mark.smoke
    @pytest.mark.smoke_data
    def test_convert_points(self):
        parsed = {
            "points": [
                {"ua": 100.2, "ug1": -1.50, "ia_A": 0.01234},
                {"ua": 120.2, "ug1": -1.00, "ia_A": 0.01500},
            ]
        }
        points = dat_to_lm19_points(parsed, vs=250.0, vh=6.3)
        assert len(points) == 2
        assert points[0]["ua"] == pytest.approx(100.2)
        assert points[0]["ug1"] == pytest.approx(-1.5)
        assert points[0]["ia"] == pytest.approx(12.34)  # A -> mA
        assert points[0]["ug2"] == pytest.approx(250.0)
        assert points[0]["uh"] == pytest.approx(6.3)
        # the format holds no screen current and no heater current
        assert "ig2" not in points[0]
        assert "ih" not in points[0]

    def test_voltages_not_given_are_no_reading(self):
        """A triode, and no heater voltage given: no Ug2, no Uh."""
        points = dat_to_lm19_points(
            {"points": [{"ua": 100.2, "ug1": -1.50, "ia_A": 0.01234}]})
        assert sorted(points[0]) == ["ia", "ua", "ug1"]


class TestGuessMeta:
    def test_guess_from_data_folder(self):
        meta = guess_meta_from_dat_filename(
            "D:/raw/curvetracedata/PCC88/data/PCC88_5_Vh=6.3V.dat",
            sample_name="PCC88_5_Vh=6.3V",
        )
        assert meta["tube_type"] == "PCC88"
        assert meta["lamp_id"] == "PCC88_5_Vh=6.3V"
        assert meta["name"] == "PCC88_5_Vh=6.3V"

    def test_guess_from_stem(self):
        meta = guess_meta_from_dat_filename("EL34_12.dat")
        assert meta["tube_type"] == "EL34"
        assert meta["lamp_id"] == "EL34_12"

    def test_guess_multi_part_tube_from_stem(self):
        meta = guess_meta_from_dat_filename("801_VT62_12.dat")
        assert meta["tube_type"] == "801_VT62"
