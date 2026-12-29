"""Unit tests for lm19.utracer_export module."""


import pytest

from lm19.utracer_export import (
    UTD_OUTPUT, UTD_TRANSFER,
    format_utd, detect_best_format, utd_filename, utd_files,
    _fmt_voltage, _fmt_current,
)
from lm19.utracer_import import parse_utd, utd_to_lm19_points


def _file_names(tube_type, points):
    """Names of the files a set of points is written as."""
    return [utd_filename(tube_type, item.screen_v)
            for item in utd_files(points)]


# ======================================================================
# Helper: build LM19 points from simple grid
# ======================================================================

def _make_output_triode_points():
    """3 Va × 5 Vg triode output data (no Ig2)."""
    points = []
    va_vals = [5.2, 25.4, 50.3]
    vg_vals = [-4.0, -3.0, -2.0, -1.0, 0.0]
    ia_data = [
        [0.00, 0.01, 0.05, 0.15, 0.35],
        [0.08, 0.22, 0.52, 1.05, 1.82],
        [0.25, 0.55, 1.12, 2.05, 3.25],
    ]
    for vi, va in enumerate(va_vals):
        for gi, vg in enumerate(vg_vals):
            points.append({
                "ua": va, "ug1": vg, "ug2": 0.0,
                "ia": ia_data[vi][gi], "ig2": 0.0,
                "uh": 12.6, "ih": 0.0,
            })
    return points


def _make_output_pentode_points():
    """3 Va × 3 Vg pentode output data (with Ig2)."""
    points = []
    va_vals = [5.0, 25.0, 50.0]
    vg_vals = [-4.0, -3.0, -2.0]
    ia_data = [
        [0.05, 0.12, 0.25],
        [0.45, 0.89, 1.56],
        [0.82, 1.55, 2.65],
    ]
    is_data = [
        [0.02, 0.04, 0.08],
        [0.08, 0.15, 0.25],
        [0.12, 0.22, 0.38],
    ]
    for vi, va in enumerate(va_vals):
        for gi, vg in enumerate(vg_vals):
            points.append({
                "ua": va, "ug1": vg, "ug2": 200.0,
                "ia": ia_data[vi][gi], "ig2": is_data[vi][gi],
                "uh": 6.3, "ih": 0.0,
            })
    return points


def _make_transfer_points():
    """6 Vg × 1 Va transfer data."""
    points = []
    vg_vals = [-50, -46, -42, -38, -34, -30]
    ia_vals = [4.626, 5.495, 6.669, 8.23, 10.291, 12.992]
    for vg, ia in zip(vg_vals, ia_vals):
        points.append({
            "ua": 325.0, "ug1": float(vg), "ug2": 250.0,
            "ia": ia, "ig2": 0.0,
            "uh": 6.3, "ih": 0.0,
        })
    return points


def _make_transfer_multi_va_points():
    """3 Vg × 3 Va transfer data."""
    points = []
    vg_vals = [-10.0, -8.0, -6.0]
    va_vals = [100.0, 200.0, 300.0]
    ia_data = [
        [0.12, 0.45, 0.89],
        [0.23, 0.67, 1.23],
        [0.45, 1.12, 2.01],
    ]
    for gi, vg in enumerate(vg_vals):
        for vi, va in enumerate(va_vals):
            points.append({
                "ua": va, "ug1": vg, "ug2": 0.0,
                "ia": ia_data[gi][vi], "ig2": 0.0,
                "uh": 6.3, "ih": 0.0,
            })
    return points


# ======================================================================
# Tests: format detection
# ======================================================================

@pytest.mark.parametrize("points, fmt", [
    ([{"ua": float(ua), "ug1": float(ug1), "ia": 0.04 * ua + ug1}
      for ua in (50, 100, 150, 200, 250, 300) for ug1 in (-1, -2, -3)], UTD_OUTPUT),
    (_make_output_triode_points(), UTD_TRANSFER),
    (_make_transfer_points(), UTD_TRANSFER),
    (_make_output_pentode_points(), UTD_OUTPUT),
    ([], UTD_OUTPUT),
], ids=["six anode voltages by three of the grid", "three by five",
        "one by six", "three by three", "no points"])
def test_the_table_runs_along_the_longer_axis(points, fmt):
    assert detect_best_format(points) == fmt


# ======================================================================
# Tests: format output triode
# ======================================================================

class TestFormatOutputTriode:

    def test_header(self):
        pts = _make_output_triode_points()
        content = format_utd(pts, fmt=UTD_OUTPUT)
        lines = content.splitlines()
        assert "Va" in lines[0]
        assert "Ia" in lines[0]
        assert "Is" not in lines[0]

    def test_step_values(self):
        pts = _make_output_triode_points()
        content = format_utd(pts, fmt=UTD_OUTPUT)
        lines = content.splitlines()
        assert "Vg = -4 V" in lines[1]
        assert "Vg = 0 V" in lines[1]

    def test_data_rows(self):
        pts = _make_output_triode_points()
        content = format_utd(pts, fmt=UTD_OUTPUT)
        lines = content.splitlines()
        # 3 data rows (Va values)
        data_lines = [l for l in lines[2:] if l.strip()]
        assert len(data_lines) == 3
        assert data_lines[0].startswith("5.2")

    def test_matrix_dimensions(self):
        pts = _make_output_triode_points()
        content = format_utd(pts, fmt=UTD_OUTPUT)
        lines = content.splitlines()
        data_lines = [l for l in lines[2:] if l.strip()]
        # Each row: 1 Va + 5 Ia values = 6 tokens
        tokens = data_lines[0].split()
        assert len(tokens) == 6


# ======================================================================
# Tests: format output pentode
# ======================================================================

class TestFormatOutputPentode:

    def test_header_has_is(self):
        pts = _make_output_pentode_points()
        content = format_utd(pts, fmt=UTD_OUTPUT)
        lines = content.splitlines()
        assert "Is" in lines[0]

    def test_interleaved_columns(self):
        pts = _make_output_pentode_points()
        content = format_utd(pts, fmt=UTD_OUTPUT)
        lines = content.splitlines()
        data_lines = [l for l in lines[2:] if l.strip()]
        # Each row: 1 Va + 3*(Ia+Is) = 7 tokens
        tokens = data_lines[0].split()
        assert len(tokens) == 7

    def test_step_values_doubled(self):
        pts = _make_output_pentode_points()
        content = format_utd(pts, fmt=UTD_OUTPUT)
        lines = content.splitlines()
        step_line = lines[1]
        # Each Vg appears twice (for Ia and Is columns)
        assert step_line.count("Vg = -4 V") == 2
        assert step_line.count("Vg = -3 V") == 2
        assert step_line.count("Vg = -2 V") == 2


# ======================================================================
# Tests: format transfer curves
# ======================================================================

class TestFormatTransfer:

    def test_header(self):
        pts = _make_transfer_points()
        content = format_utd(pts, fmt="transfer")
        lines = content.splitlines()
        assert "Vg" in lines[0]
        assert "Ia" in lines[0]

    def test_step_values(self):
        pts = _make_transfer_points()
        content = format_utd(pts, fmt="transfer")
        lines = content.splitlines()
        assert "Va = 325 V" in lines[1]

    def test_multi_va_transfer(self):
        pts = _make_transfer_multi_va_points()
        content = format_utd(pts, fmt="transfer")
        lines = content.splitlines()
        assert "Va = 100 V" in lines[1]
        assert "Va = 200 V" in lines[1]
        assert "Va = 300 V" in lines[1]
        data_lines = [l for l in lines[2:] if l.strip()]
        assert len(data_lines) == 3  # 3 Vg values


# ======================================================================
# Tests: names of the files
# ======================================================================

class TestSuggestFilename:

    def test_pentode_with_ug2(self):
        pts = _make_output_pentode_points()
        assert _file_names("EL84", pts) == ["EL84_200.utd"]

    def test_triode_no_ug2(self):
        pts = _make_output_triode_points()
        assert _file_names("ECC81", pts) == ["ECC81.utd"]


# ======================================================================
# Tests: round-trip export → import
# ======================================================================

@pytest.mark.parametrize("make, fmt, vs, steps, rows, screen", [
    (_make_output_triode_points, UTD_OUTPUT, 0.0, 5, 3, False),
    (_make_output_pentode_points, UTD_OUTPUT, 200.0, 3, 3, True),
    (_make_transfer_points, UTD_TRANSFER, 250.0, 1, 6, False),
    (_make_transfer_multi_va_points, UTD_TRANSFER, 0.0, 3, 3, False),
], ids=["a triode along the anode", "a pentode along the anode",
        "one curve along the grid", "three curves along the grid"])
def test_a_file_written_is_read_back_as_it_was(make, fmt, vs, steps, rows, screen, written):
    """Every point comes back with the voltages and currents it had; the
    current of the screen only where the file holds one."""
    original = make()
    path = written(format_utd(original, fmt=fmt))
    parsed = parse_utd(path)
    assert (parsed["format"], parsed["has_is"]) == (fmt, screen)
    assert (len(parsed["step_values"]), len(parsed["x_values"])) == (steps, rows)

    def at(point):
        return point["ua"], point["ug1"]

    back = utd_to_lm19_points(parsed, vs=vs, vh=6.3)
    assert len(back) == len(original)
    for was, now in zip(sorted(original, key=at), sorted(back, key=at)):
        assert at(now) == pytest.approx(at(was), abs=0.05)
        assert now["ia"] == pytest.approx(was["ia"], abs=0.005)
        assert ("ig2" in now) is screen
        if screen:
            assert now["ig2"] == pytest.approx(was["ig2"], abs=0.005)


class TestEdgeCases:

    def test_empty_points_raises(self):
        with pytest.raises(ValueError):
            format_utd([])

    def test_single_point(self):
        pts = [{"ua": 100.0, "ug1": -2.0, "ug2": 0.0,
                "ia": 5.0, "ig2": 0.0, "uh": 6.3, "ih": 0.0}]
        content = format_utd(pts, fmt=UTD_OUTPUT)
        lines = content.splitlines()
        assert "Va" in lines[0]
        data_lines = [l for l in lines[2:] if l.strip()]
        assert len(data_lines) == 1


# ======================================================================
# Tests: _fmt_voltage / _fmt_current helpers
# ======================================================================

@pytest.mark.parametrize("volts, text", [
    (0.0, "0"), (-4.0, "-4"), (100.0, "100"), (5.2, "5.2"), (-3.5, "-3.5"),
    (-3.75, "-3.75"), (0.25, "0.25")])
def test_a_voltage_is_written_with_the_decimals_it_has(volts, text):
    assert _fmt_voltage(volts) == text


@pytest.mark.parametrize("milliamps, text", [
    (0.0, "0.000"), (0.0004, "0.000"), (-0.0004, "0.000"), (0.001, "0.001"),
    (0.05, "0.050"), (1.234, "1.234"), (-0.5, "-0.500"), (100.5, "100.500")])
def test_a_current_is_written_to_a_microampere(milliamps, text):
    """Under half of one it is nothing, and nothing has no sign."""
    assert _fmt_current(milliamps) == text


# ======================================================================
# Tests: negative ig2
# ======================================================================

class TestNegativeIg2:
    """Negative ig2 (leakage, secondary emission) should preserve Is column."""

    def test_negative_ig2_triggers_is_column(self):
        pts = [
            {"ua": 50.0, "ug1": -2.0, "ug2": 200.0,
             "ia": 5.0, "ig2": -0.05, "uh": 6.3, "ih": 0.0},
            {"ua": 100.0, "ug1": -2.0, "ug2": 200.0,
             "ia": 10.0, "ig2": -0.03, "uh": 6.3, "ih": 0.0},
        ]
        content = format_utd(pts, fmt=UTD_OUTPUT)
        assert "Is" in content.splitlines()[0]

    def test_negative_ig2_round_trip(self, written):
        pts = [
            {"ua": 50.0, "ug1": -2.0, "ug2": 200.0,
             "ia": 5.0, "ig2": -0.1, "uh": 6.3, "ih": 0.0},
            {"ua": 100.0, "ug1": -2.0, "ug2": 200.0,
             "ia": 10.0, "ig2": -0.05, "uh": 6.3, "ih": 0.0},
        ]
        content = format_utd(pts, fmt=UTD_OUTPUT)
        path = written(content, ".utd")
        parsed = parse_utd(path)
        assert parsed["has_is"]
        reimported = utd_to_lm19_points(parsed, vs=200.0)
        for o, r in zip(
            sorted(pts, key=lambda p: p["ua"]),
            sorted(reimported, key=lambda p: p["ua"]),
        ):
            assert o["ig2"] == pytest.approx(r["ig2"], abs=0.005)


# ======================================================================
# Tests: sparse grid
# ======================================================================

class TestSparseGrid:
    """Missing (ua, ug1) combinations are written as 0.0 — the format
    has no empty cell — and the one that cannot be a reading (a zero
    above a current of the same grid level) is not imported back."""

    def test_sparse_fills_zeros(self, written):
        pts = [
            {"ua": 50.0, "ug1": -4.0, "ug2": 0.0,
             "ia": 1.0, "ig2": 0.0, "uh": 6.3, "ih": 0.0},
            {"ua": 100.0, "ug1": -2.0, "ug2": 0.0,
             "ia": 5.0, "ig2": 0.0, "uh": 6.3, "ih": 0.0},
        ]
        content = format_utd(pts, fmt=UTD_OUTPUT)
        path = written(content, ".utd")
        parsed = parse_utd(path)
        # 2 Va × 2 Vg = 4 points, but only 2 had data
        assert len(parsed["x_values"]) == 2
        assert len(parsed["step_values"]) == 2
        assert parsed["ia_matrix"] == [[1.0, 0.0], [0.0, 5.0]]
        reimported = utd_to_lm19_points(parsed)
        by_key = {(round(p["ua"], 1), round(p["ug1"], 2)): p for p in reimported}
        # a zero where a more negative grid level reads a current at the
        # same anode voltage is no reading
        assert (50.0, -2.0) not in by_key
        # nor is a zero above the reading of its own curve
        assert (100.0, -4.0) not in by_key
        assert len(reimported) == 2


# ======================================================================
# Tests: lossy fields (ug2, uh not preserved in .utd)
# ======================================================================

class TestLossyFields:
    """Ug2 and Uh are NOT stored in .utd — verify this is handled."""

    def test_ug2_not_in_file(self):
        pts = _make_output_pentode_points()  # ug2=200
        content = format_utd(pts, fmt=UTD_OUTPUT)
        # Vs is not anywhere in the .utd content
        assert "200" not in content.splitlines()[0]
        assert "200" not in content.splitlines()[1]

    def test_reimport_with_wrong_vs(self, written):
        pts = _make_output_pentode_points()  # ug2=200
        content = format_utd(pts, fmt=UTD_OUTPUT)
        path = written(content, ".utd")
        parsed = parse_utd(path)
        # Vs left at 0: the points carry no screen voltage at all
        reimported = utd_to_lm19_points(parsed, vs=0.0)
        assert ["ug2" in p for p in reimported] == [False] * len(pts)

    def test_uh_always_from_parameter(self, written):
        pts = _make_transfer_points()  # uh=6.3
        content = format_utd(pts, fmt="transfer")
        path = written(content, ".utd")
        parsed = parse_utd(path)
        reimported = utd_to_lm19_points(parsed, vs=250.0, vh=12.6)
        assert [p["uh"] for p in reimported] == [pytest.approx(12.6)] * len(pts)


# ======================================================================
# Tests: pentode transfer round-trip
# ======================================================================

class TestRoundTripPentodeTransfer:
    """Pentode data exported as transfer curves with Is columns."""

    def test_pentode_transfer_round_trip(self, written):
        pts = _make_output_pentode_points()
        content = format_utd(pts, fmt="transfer")
        lines = content.splitlines()
        assert "Vg" in lines[0]
        assert "Is" in lines[0]

        path = written(content, ".utd")
        parsed = parse_utd(path)
        assert parsed["format"] == "transfer"
        assert parsed["has_is"]
        reimported = utd_to_lm19_points(parsed, vs=200.0)
        assert len(reimported) == len(pts)


# ======================================================================
# Tests: auto-detect format (fmt=None)
# ======================================================================

class TestAutoDetectIntegration:

    def test_auto_detect_transfer(self):
        pts = _make_transfer_points()  # 6 Vg, 1 Va → transfer
        content = format_utd(pts)
        assert "Vg" in content.splitlines()[0]

    def test_auto_detect_output(self):
        """Equal counts → output (>= rule)."""
        pts = _make_output_pentode_points()  # 3 Va, 3 Vg → output
        content = format_utd(pts)
        assert "Va" in content.splitlines()[0]


# ======================================================================
# Tests: names of the files, edge cases
# ======================================================================

class TestSuggestFilenameEdge:

    def test_empty_tube_type(self):
        pts = [{"ua": 100, "ug1": -2, "ug2": 0, "ia": 5,
                "ig2": 0, "uh": 6.3, "ih": 0}]
        assert _file_names("", pts) == ["unknown.utd"]
        assert utd_filename("", 250.0) == "unknown_250.utd"

    def test_empty_points(self):
        assert _file_names("ECC81", []) == []

    def test_mixed_ug2_is_a_file_per_level(self):
        pts = [
            {"ua": 100, "ug1": -2, "ug2": 150, "ia": 5,
             "ig2": 0.1, "uh": 6.3, "ih": 0},
            {"ua": 100, "ug1": -4, "ug2": 250, "ia": 3,
             "ig2": 0.1, "uh": 6.3, "ih": 0},
        ]
        assert _file_names("EL84", pts) == ["EL84_150.utd", "EL84_250.utd"]

    def test_a_reading_of_an_absent_screen_is_no_screen(self):
        """The channel of an absent screen reads a fraction of a volt."""
        pts = [{"ua": 100, "ug1": -2, "ug2": 0.3, "ia": 5,
                "ig2": 0, "uh": 6.3, "ih": 0}]
        assert _file_names("ECC81", pts) == ["ECC81.utd"]


# ======================================================================
# Tests: Vg with 0.25V steps (regression for _fmt_voltage bug)
# ======================================================================

class TestFractionalVgSteps:
    """Verify that 0.25V Vg steps survive round-trip."""

    def test_025v_steps_round_trip(self, written):
        pts = []
        for ua in [50.0, 100.0]:
            for vg in [-3.0, -2.75, -2.5, -2.25, -2.0]:
                pts.append({"ua": ua, "ug1": vg, "ug2": 0.0,
                            "ia": abs(vg) * ua / 100, "ig2": 0.0,
                            "uh": 6.3, "ih": 0.0})
        content = format_utd(pts, fmt=UTD_OUTPUT)
        # Verify step line preserves .25 / .75
        assert "-2.75" in content
        assert "-2.25" in content

        path = written(content, ".utd")
        parsed = parse_utd(path)
        assert parsed["step_values"] == [-3.0, -2.75, -2.5, -2.25, -2.0]
