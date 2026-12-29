"""The results of a push-pull pair say what their figures are.

The panel of a pair printed the current of the composite (the
difference of the two tubes, symmetric about zero) under the name "Ia
range", had no anode dissipation of a tube against its limit, showed
the headroom of ONE tube (limited by its own cut-off) beside a drive
twice as large, and named limits and methods by their codes.
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

import pytest

from PySide6.QtWidgets import QApplication

from app.amplifier_report import (
    HD2_DECIMALS_PAIR,
    METHOD_LABEL_KEYS,
    drive_limit_text,
    format_source_results,
    harmonics_line,
    method_label,
    pair_dissipation_line,
    pair_drive_limit_lines,
    swing_lines,
)
from app.amp_results_text import pair_html
from app.ui_theme import (
    PA_RATIO_GOOD_MAX,
    PA_RATIO_WARN_MAX,
    level_color_low_good,
)
from i18n_setup import t
from lm19.amp_engine import AmplifierEngine, AmpParams
from lm19.amplifier import ResistiveLoadLine, compute_headroom
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    CIRCUIT_SE,
    DRIVE_LIMITS,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_CHEBYSHEV_PP,
    HD_METHOD_DFT,
    HD_METHOD_DFT_PP,
    HD_METHOD_TAGS,
    KEY_HD3_NOT_READ,
    LIMIT_CUTOFF,
    LIMIT_DATA,
    LIMIT_GRID_CURRENT,
)
from lm19.constants import SOURCE_MEASUREMENTS
from lm19.label_formats import NO_VALUE
from lm19.optimizer import OptimizerResult, OptPoint
from tests._main_window import window_after_a_run

pytestmark = [pytest.mark.smoke_ui]

UB = 300.0
UG2_SCAN = 250.0
PA_MAX_W = 12.0
WINDING_KOHM = 0.1
MW_PER_W = 1000.0


def _analysis(el84: Tuple[object, List[Dict]], circuit: str,
              with_model: bool, **fields: object) -> object:
    model, points = el84
    engine = AmplifierEngine()
    engine.set_data(points, series_labels={}, srk=None, is_triode=False,
                    series_models={0: model} if with_model else None)
    base: Dict[str, object] = dict(
        circuit=circuit, ub=UB, ug1_bias=-11.0, half_swing=9.0, ra=5.2,
        pp_raa=8.0, pp_ra_dc=WINDING_KOHM, ug2_filter=UG2_SCAN,
        hd_method=HD_METHOD_DFT if with_model else HD_METHOD_5POINT,
        series_id=0, sources=[SOURCE_MEASUREMENTS], pa_max=PA_MAX_W)
    base.update(fields)
    return engine.analyze(AmpParams(**base))


def _plain(html: str) -> str:
    return re.sub(r"<[^>]+>", "", html.replace("<br>", "\n"))


# ── the current ───────────────────────────────────────────────────────

class TestTheCurrentOfAPairIsNamed:

    DIST = {"i_min": -49.5, "i_max": 49.2, "iq_per_tube": 13.2,
            "i_min_per_tube": 0.24}

    def _lines(self, dist: Dict, pair: bool) -> List[str]:
        return swing_lines(dist, pair=pair)

    def test_it_is_the_current_of_the_composite(self) -> None:
        lines = self._lines(self.DIST, pair=True)
        assert t("amp.pp_composite_ia_line", lo="-49.5", hi="49.2") in lines
        assert t("amp.swing_ia_line", lo="-49.5", hi="49.2") not in lines

    def test_a_single_tube_keeps_its_line(self) -> None:
        lines = self._lines({"i_min": 4.0, "i_max": 61.5}, pair=False)
        assert lines == [t("amp.swing_ia_line", lo="4.0", hi="61.5")]

    def test_nor_does_it_go_below_nothing(self) -> None:
        """A curve put through its readings does, by a tenth of a milliampere."""
        lines = self._lines({"i_min": -0.1, "i_max": 61.5}, pair=False)
        assert lines == [t("amp.swing_ia_line", lo="0.0", hi="61.5")]

    def test_the_tube_is_told_beside_it(self) -> None:
        lines = self._lines(self.DIST, pair=True)
        assert t("amp.pp_tube_ia_line", iq="13.2", imin="0.2") in lines
        assert t("amp.iq_per_tube_line", iq="13.2") not in lines

    def test_a_tube_does_not_carry_less_than_nothing(self) -> None:
        lines = self._lines({**self.DIST, "i_min_per_tube": -0.3},
                            pair=True)
        assert t("amp.pp_tube_ia_line", iq="13.2", imin="0.0") in lines

    def test_without_its_lowest_current_the_rest_current_stays(self) -> None:
        dist = {k: v for k, v in self.DIST.items() if k != "i_min_per_tube"}
        assert t("amp.iq_per_tube_line", iq="13.2") in self._lines(
            dist, pair=True)


# ── the dissipation ───────────────────────────────────────────────────

class TestTheDissipationOfATubeAgainstItsLimit:

    REST_MA = 36.0

    def _rest_w(self) -> float:
        return (UB - self.REST_MA * WINDING_KOHM) * self.REST_MA / MW_PER_W

    def test_at_rest(self) -> None:
        line = pair_dissipation_line(
            {"iq_per_tube": self.REST_MA}, UB, WINDING_KOHM, PA_MAX_W)
        assert self._rest_w() == pytest.approx(10.67, abs=0.005)
        assert t("amp.pp_pa_rest_line", pa="10.67", max_pa="12") in line

    def test_under_signal_where_the_method_went_over_the_cycle(self) -> None:
        line = pair_dissipation_line(
            {"iq_per_tube": self.REST_MA, "pa_avg_mw": 11400.0},
            UB, WINDING_KOHM, PA_MAX_W)
        assert t("amp.pp_pa_signal_line", pa="10.67", avg="11.40",
                 max_pa="12") in line

    @pytest.mark.parametrize("rest_ma, signal_mw", [
        (10.0, 13500.0),          # idles cool, cooks under signal
        (44.0, 5000.0),           # idles above the limit
    ])
    def test_the_colour_is_that_of_the_worse_of_the_two(
            self, rest_ma: float, signal_mw: float) -> None:
        rest_w = (UB - rest_ma * WINDING_KOHM) * rest_ma / MW_PER_W
        worst = max(rest_w, signal_mw / MW_PER_W) / PA_MAX_W
        better = min(rest_w, signal_mw / MW_PER_W) / PA_MAX_W
        bad = level_color_low_good(
            worst, PA_RATIO_GOOD_MAX, PA_RATIO_WARN_MAX)
        assert bad != level_color_low_good(
            better, PA_RATIO_GOOD_MAX, PA_RATIO_WARN_MAX)
        line = pair_dissipation_line(
            {"iq_per_tube": rest_ma, "pa_avg_mw": signal_mw},
            UB, WINDING_KOHM, PA_MAX_W)
        assert f"color:{bad}" in line

    def test_the_winding_takes_its_drop(self) -> None:
        line = pair_dissipation_line(
            {"iq_per_tube": self.REST_MA}, UB, 1.0, PA_MAX_W)
        assert t("amp.pp_pa_rest_line", pa="9.50", max_pa="12") in line

    def test_without_a_rest_current_there_is_no_line(self) -> None:
        assert pair_dissipation_line(
            {"pa_avg_mw": 5000.0}, UB, WINDING_KOHM, PA_MAX_W) is None

    def test_without_a_limit_the_figure_is_still_shown(self) -> None:
        line = pair_dissipation_line(
            {"iq_per_tube": self.REST_MA}, UB, WINDING_KOHM, 0.0)
        assert t("amp.pp_pa_rest_line", pa="10.67", max_pa="0") in line


# ── the limit of the drive ────────────────────────────────────────────

class TestTheDriveLimitOfAPair:

    def _headroom(self, clip_neg: str) -> Dict:
        return {"max_swing": 2.0, "swing_neg": 2.0, "swing_pos": 11.0,
                "clip_neg": clip_neg, "clip_pos": LIMIT_GRID_CURRENT}

    def test_it_is_the_positive_side(self) -> None:
        lines = pair_drive_limit_lines(self._headroom(LIMIT_DATA))
        assert lines == [t("amp.pp_drive_limit_line", swing="11.0",
                           reason=drive_limit_text(LIMIT_GRID_CURRENT))]

    def test_where_a_tube_cuts_off_class_a_ends(self) -> None:
        lines = pair_drive_limit_lines(self._headroom(LIMIT_CUTOFF))
        assert lines[1:] == [t("amp.pp_class_a_reach_line", swing="2.0")]

    @pytest.mark.parametrize("other", sorted(DRIVE_LIMITS - {LIMIT_CUTOFF}))
    def test_another_limit_below_is_no_cut_off(self, other: str) -> None:
        assert len(pair_drive_limit_lines(self._headroom(other))) == 1

    def test_no_headroom_no_lines(self) -> None:
        assert pair_drive_limit_lines(None) == []


# ── words for codes ───────────────────────────────────────────────────

class TestLimitsAndMethodsAreSaidInWords:

    @pytest.mark.parametrize("limit", sorted(DRIVE_LIMITS))
    def test_a_limit_is_not_shown_as_its_code(self, limit: str) -> None:
        assert drive_limit_text(limit) != limit
        assert "amp." not in drive_limit_text(limit)

    def test_a_limit_without_a_text_stays_visible(self) -> None:
        assert drive_limit_text("a_new_limit") == "a_new_limit"

    def test_the_headroom_names_its_limits_from_the_registry(
            self, el84: Tuple[object, List[Dict]]) -> None:
        from lm19.amplifier import find_intersections
        isects = find_intersections(
            el84[1], ResistiveLoadLine(UB, 5.2), ug2_filter=UG2_SCAN)
        below, above = set(), set()
        for bias in (-12.0, -7.5, -3.0):
            headroom = compute_headroom(isects, bias)
            below.add(headroom["clip_neg"])
            above.add(headroom["clip_pos"])
        assert below | above <= DRIVE_LIMITS
        # each side names its own limit
        assert LIMIT_GRID_CURRENT in above and LIMIT_GRID_CURRENT not in below
        assert LIMIT_CUTOFF not in above

    def test_every_method_has_a_name(self) -> None:
        # the methods a request names and those that label figures
        assert set(METHOD_LABEL_KEYS) == HD_METHOD_TAGS
        for method in sorted(HD_METHOD_TAGS):
            assert method_label(method) == t(METHOD_LABEL_KEYS[method])
            assert not method_label(method).startswith("amp.")

    def test_a_pair_variant_goes_by_the_name_of_the_method(self) -> None:
        assert method_label(HD_METHOD_DFT_PP) == method_label(HD_METHOD_DFT)
        assert method_label(HD_METHOD_DFT_PP) != HD_METHOD_DFT_PP
        assert method_label(HD_METHOD_CHEBYSHEV_PP) == method_label(
            HD_METHOD_CHEBYSHEV)

    def test_the_methods_go_by_different_names(self) -> None:
        names = [method_label(method) for method in (
            HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT)]
        assert len(set(names)) == len(names)

    def test_a_method_without_a_name_stays_visible(self) -> None:
        assert method_label("a_new_method") == "a_new_method"


# ── the panels ────────────────────────────────────────────────────────

class TestThePanelOfAPair:

    @pytest.mark.parametrize("with_model", [False, True])
    def test_it_says_what_its_figures_are(
            self, qapp: QApplication, el84: Tuple[object, List[Dict]],
            with_model: bool) -> None:
        result = _analysis(el84, CIRCUIT_PP, with_model)
        dist = result.pp_dist
        text = _plain(pair_html(result, result.params))
        assert t("amp.pp_composite_ia_line", lo=f"{dist['i_min']:.1f}",
                 hi=f"{dist['i_max']:.1f}") in text
        assert t("amp.swing_ia_line", lo=f"{dist['i_min']:.1f}",
                 hi=f"{dist['i_max']:.1f}") not in text
        rest = dist["iq_per_tube"]
        rest_w = (UB - rest * WINDING_KOHM) * rest / MW_PER_W
        assert f"{rest_w:.2f} W" in text and f"{PA_MAX_W:.4g} W" in text
        if with_model:
            assert t("amp.pp_pa_signal_line", pa=f"{rest_w:.2f}",
                     avg=f"{dist['pa_avg_mw'] / MW_PER_W:.2f}",
                     max_pa=f"{PA_MAX_W:.4g}") in text
        headroom = result.per_source[SOURCE_MEASUREMENTS].headroom
        assert t("amp.pp_drive_limit_line",
                 swing=f"{headroom['swing_pos']:.1f}",
                 reason=drive_limit_text(headroom["clip_pos"])) in text
        assert t("amp.opt_method_used",
                 method=method_label(dist["method"])) in text
        assert f"HD2={dist['hd2']:.2f}%" in text and f"HD3={dist['hd3']:.2f}%" in text
        assert "%{" not in text
        for code in sorted(DRIVE_LIMITS | {HD_METHOD_CHEBYSHEV_PP,
                                           HD_METHOD_DFT_PP}):
            assert code not in text, code

    def test_the_drive_shown_is_not_above_its_limit(
            self, qapp: QApplication,
            el84: Tuple[object, List[Dict]]) -> None:
        """The headroom of one tube stood below the drive of the pair."""
        result = _analysis(el84, CIRCUIT_PP, with_model=True)
        headroom = result.per_source[SOURCE_MEASUREMENTS].headroom
        assert headroom["max_swing"] < result.pp_dist["half_swing"]
        assert headroom["swing_pos"] >= result.pp_dist["half_swing"]
        text = _plain(pair_html(result, result.params))
        assert t("amp.headroom_short",
                 swing=f"{headroom['max_swing']:.1f}") not in text


class TestTheHarmonicsOfAPair:
    """The line read "HD3=0.69 THD=0.69%%{hd2_only}": the placeholder of a
    mark the pair never filled, and no unit after the third harmonic."""

    DIST = {"hd2": 0.113, "hd3": 0.686, "thd": 0.697, "pout_mw": 964.0}

    def test_each_has_its_unit_and_nothing_is_left_over(self) -> None:
        line = harmonics_line(self.DIST, HD2_DECIMALS_PAIR)
        assert "HD2=0.11%" in line and "HD3=0.69%" in line
        assert "THD=0.70%<" in line
        assert "%{" not in line

    def test_a_third_harmonic_not_read_is_no_figure(self) -> None:
        line = harmonics_line(dict(self.DIST, hd3=None, **{KEY_HD3_NOT_READ: True}),
                              HD2_DECIMALS_PAIR)
        assert f"HD3={NO_VALUE} " in line
        assert t("amp.thd_hd2_only") in line


class TestThePanelOfASingleTube:

    def test_its_limits_and_method_are_words_too(
            self, el84: Tuple[object, List[Dict]]) -> None:
        result = _analysis(el84, CIRCUIT_SE, with_model=False,
                           ug1_bias=-7.5, half_swing=3.0)
        source = result.per_source[SOURCE_MEASUREMENTS]
        text = _plain(format_source_results(
            source, PA_MAX_W, ug2_filter=UG2_SCAN))
        assert t("amp.clip_note",
                 neg=drive_limit_text(source.headroom["clip_neg"]),
                 pos=drive_limit_text(source.headroom["clip_pos"])) in text
        assert source.method_used == HD_METHOD_5POINT
        assert t("amp.opt_method_used",
                 method=method_label(HD_METHOD_5POINT)) in text
        assert t("amp.swing_ia_line",
                 lo=f"{source.dist['i_min']:.1f}",
                 hi=f"{source.dist['i_max']:.1f}") in text
        for code in sorted(DRIVE_LIMITS):
            assert code not in text, code


class TestTheStatusOfTheOptimizer:

    def test_the_method_of_the_best_point_goes_by_its_name(
            self, qapp: QApplication) -> None:
        host = window_after_a_run()
        best = OptPoint(
            ub=UB, ug2=UG2_SCAN, ug1=-11.0, ra=8.0, thd=3.5, hd2=1.0,
            hd3=0.5, pout_mw=11000.0, pa_mw=10000.0, ia_0=36.0, ua_0=UB,
            amp_class="AB", max_swing=9.0, half_swing=9.0,
            hd_method=HD_METHOD_DFT_PP)
        host.optimizer._on_finished(OptimizerResult(grid_points=[best], best=best))
        status = host.panel.optimizer.set_status.call_args[0][0]
        assert t("amp.opt_method_used",
                 method=method_label(HD_METHOD_DFT_PP)) in status
        assert HD_METHOD_DFT_PP not in status
