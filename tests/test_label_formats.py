"""Unit tests for lm19/label_formats.py.

``format_label`` is the single source of truth for value display across 8+
render/UI modules — an unnoticed format regression would ripple to every graph
label.
"""
import string

import pytest

from lm19.label_formats import (
    LABEL_FORMATS, WARNING_MARK, format_label, power_against_limit, warned)


class TestTheWarningMark:
    def test_the_line_it_makes(self):
        assert WARNING_MARK == "\N{WARNING SIGN}"
        assert warned("the port is gone") == f"{WARNING_MARK} the port is gone"


class TestFormatLabel:
    def test_known_kinds_basic(self):
        assert format_label("ug1", -1.5) == "Ug1 -1.5 V"
        assert format_label("ua", 250.0) == "Ua 250 V"
        assert format_label("ia", 12.5) == "Ia 12.50 mA"
        assert format_label("ih", 0.3) == "Ih 0.300 A"
        assert format_label("ra", 8.0) == "Ra=8.0kΩ"

    def test_negative_and_zero(self):
        assert format_label("ug1", 0.0) == "Ug1 0.0 V"
        assert format_label("ug1_short", -2.0) == "-2.0V"
        assert format_label("pa", 0.0) == "Pa 0.00 W"

    def test_multikey_formats(self):
        assert format_label("hd", hd2=2.3, hd3=0.1) == "HD2=2.3%  HD3=0.1%"
        assert format_label("load", 5.2, name="Raa") == "Raa=5.2kΩ"

    @pytest.mark.parametrize("value, limit, text", [
        (12.0, 12.5, "12.00/12.5 W"),
        (0.245, 0.24, "0.245/0.24 W"),          # over it, and reads so
        (0.2404, 0.24, "0.2404/0.24 W"),
        (0.3, 0.24, "0.30/0.24 W"),             # no more decimals than it takes
        (0.24, 0.24, "0.24/0.24 W"),            # at it is not over it
        (0.2399, 0.24, "0.24/0.24 W"),
        (0.4561, 0.456, "0.46/0.456 W"),
        (50.4, 50.4, "50.40/50.4 W")])
    def test_a_power_over_its_limit_reads_over_it(self, value, limit, text):
        assert power_against_limit(value, limit) == text

    def test_an_unknown_kind_is_an_error(self):
        with pytest.raises(KeyError):
            format_label("nonexistent", 42.0)

    def test_value_only_precision_pinned(self):
        """Pin the precision of representative value-only formats so a
        regression (e.g. .2f -> .0f) is caught, not just non-emptiness."""
        assert format_label("ua_value", 250.0) == "250"     # .0f
        assert format_label("ug1_value", -1.5) == "-1.50"   # .2f
        assert format_label("ia_unit", 12.5) == "12.50 mA"  # .2f
        assert format_label("ih_unit", 0.3) == "0.300 A"    # .3f
        assert format_label("mu", 12.3) == "12.3"           # .1f
        assert format_label("pct", 42.0) == "42%"           # .0f

    def test_every_value_only_format_renders(self):
        """Every format whose only placeholder is {value} must render a
        non-empty string for a plain float (catches a malformed format string)."""
        checked = 0
        for kind, fmt in LABEL_FORMATS.items():
            fields = {fn for _, fn, _, _ in string.Formatter().parse(fmt) if fn}
            if fields <= {"value"}:
                out = format_label(kind, 1.5)
                assert isinstance(out, str) and out, f"{kind} rendered empty"
                checked += 1
        assert checked >= 1, "no value-only formats exercised"
