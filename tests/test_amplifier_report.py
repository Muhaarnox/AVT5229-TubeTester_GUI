"""Unit tests for app/amplifier_report.py pure formatting helpers.

Covers the i18n-independent helpers;
the full HTML assembly is exercised via the amplifier-tab smoke tests.
"""

import json
import re
from pathlib import Path

import pytest

from app.amplifier_report import dist_error_html
from i18n_setup import t
from lm19.amplifier.constants import (
    DIST_ERR_BIAS_AT_EDGE,
    DIST_ERR_BIAS_OUTSIDE,
    DIST_ERR_NO_SIGNAL,
    DIST_ERR_SPARSE_DATA,
)
from lm19.label_formats import MINUS_SIGN, watts_text


@pytest.mark.parametrize("milliwatts, written", [
    (12000.0, "12.000"), (4213.0, "4.213"), (100.0, "0.100"),
    # (of a small tube: "0.015", and nothing at all of the last)
    (99.94, "0.0999"), (15.31, "0.0153"), (0.437, "0.000437"), (0.0, "0")])
def test_a_power_in_watts_keeps_its_digits(milliwatts: float, written: str) -> None:
    assert watts_text(milliwatts) == written


class TestDistErrorHtml:
    def test_none_and_empty_give_generic(self):
        assert dist_error_html(None) == dist_error_html("")

    def test_unknown_code_falls_back_to_generic(self):
        # An unrecognised code must produce the same generic message as no
        # code — never the raw 'amp.dist_err_<code>' key.
        generic = dist_error_html(None)
        assert dist_error_html("totally_unknown_code_xyz") == generic
        assert "dist_err_totally" not in dist_error_html("totally_unknown_code_xyz")

    def test_bias_outside_with_params_names_the_range(self):
        """The diagnostic must tell the user WHAT range is valid, not just
        that theirs is not."""
        html = dist_error_html(
            DIST_ERR_BIAS_OUTSIDE,
            {"lo": -20.0, "hi": -2.0, "bias": -25.0})
        assert html == t(f"amp.dist_err_{DIST_ERR_BIAS_OUTSIDE}_range",
                         lo=f"{MINUS_SIGN}20", hi=f"{MINUS_SIGN}2", bias=f"{MINUS_SIGN}25")

    def test_bias_at_edge_with_params_names_the_range(self):
        html = dist_error_html(
            DIST_ERR_BIAS_AT_EDGE,
            {"lo": -20.0, "hi": -2.0, "bias": -19.55})
        # (as it stands in the field, to its last figure)
        assert html == t(f"amp.dist_err_{DIST_ERR_BIAS_AT_EDGE}_range",
                         lo=f"{MINUS_SIGN}20", hi=f"{MINUS_SIGN}2", bias=f"{MINUS_SIGN}19.55")

    @pytest.mark.parametrize("path", sorted((Path(__file__).resolve().parents[1] / "locales").glob("*.json")),
                             ids=lambda path: path.stem)
    def test_no_sign_of_the_words_is_taken_for_a_tag(self, path):
        """They go into a label of rich text: "too small (< 0.1 V). Increase
        Swing ..." stood there as "too small ("."""
        told = {key: text for key, text in json.loads(path.read_text(encoding="utf-8"))["amp"].items()
                if key.startswith("dist_err_")}
        assert len(told) > 10
        assert [key for key, text in told.items() if re.search(r"<(?![/a-z])", text)] == []

    def test_params_without_range_key_fall_back(self):
        """A code with params but no `_range` locale key keeps the plain
        message — never leaks raw placeholders."""
        plain = dist_error_html(DIST_ERR_SPARSE_DATA)
        assert dist_error_html(DIST_ERR_SPARSE_DATA,
                               {"lo": 1.0, "hi": 2.0}) == plain

    def test_no_params_keeps_legacy_message(self):
        html = dist_error_html(DIST_ERR_BIAS_OUTSIDE)
        assert "outside the measured" in html
        assert "%{" not in html

    def test_no_signal_with_params_shows_flat_window(self):
        html = dist_error_html(
            DIST_ERR_NO_SIGNAL, {"imin": 5.02, "imax": 5.04, "b1": "0.003"})
        assert "5.0" in html and "0.003" in html   # b1 string not mangled
        assert "%{" not in html


class TestWindowB1Probe:
    @staticmethod
    def _isects(ias):
        return [{"ua": 100.0 + 10 * i, "ug1": -12.0 + 2.0 * i, "ia": ia}
                for i, ia in enumerate(ias)]

    def test_flat_window_diagnosed_as_no_signal(self):
        from lm19.amplifier import diagnose_distortion, window_b1_probe
        flat = self._isects([5.0] * 6)
        probe = window_b1_probe(flat, ug1_bias=-7.0)
        assert probe is not None and probe["b1"] <= 0.01
        assert diagnose_distortion(flat, ug1_bias=-7.0) == DIST_ERR_NO_SIGNAL

    def test_sloped_window_stays_healthy(self):
        from lm19.amplifier import diagnose_distortion, window_b1_probe
        sloped = self._isects([1.0, 3.0, 5.0, 7.0, 9.0, 11.0])
        probe = window_b1_probe(sloped, ug1_bias=-7.0)
        assert probe is not None and probe["b1"] > 0.01
        # a healthy window must NOT be misdiagnosed as no_signal
        assert diagnose_distortion(sloped, ug1_bias=-7.0) != DIST_ERR_NO_SIGNAL

    def test_m_shaped_window_uses_half_points(self):
        """Window edges carry EQUAL current but the half-points differ:
        the fundamental is NOT zero — a probe that only looks at the
        edges would falsely report no_signal."""
        from lm19.amplifier import window_b1_probe
        # window is -12…-4 (center snaps to -8): edges ia 5.0 == 5.0,
        # half-points ia 3.0 vs 6.0 → true b1 = 1.0, edges-only b1 = 0
        m_shaped = self._isects([5.0, 3.0, 4.0, 6.0, 5.0, 9.0])
        probe = window_b1_probe(m_shaped, ug1_bias=-7.0)
        assert probe is not None and probe["b1"] > 0.01
