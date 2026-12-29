"""A refused harmonic method falls back to 5-point, and says so.

Chebyshev needs more crossings inside the swing window than 5-point
does, so a scan on a coarse grid could leave the panel with no numbers
at all -- and the refusal arrived as the catch-all ``unknown``, because
the upfront checks are 5-point-shaped and all of them pass.

The rule now: retry once with 5-point, report the substitution, and
relabel the result. The label matters as much as the number -- a
fallback that keeps the requested method's name is a lie about how the
figure was obtained.

Pinned here: the rule itself, both routers that use it (a private copy
in either would be a divergent rule), the relabelling, and the negative
space -- no fallback when nothing refused, and none when 5-point itself
is what refused.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

from tests._sim_rig import open_link, run_and_stamp, scan_settings
from lm19.amp_engine import (
    WARN_HD_FALLBACK_5POINT,
    AmplifierEngine,
    AmpParams,
    fallback_to_5point,
)
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
)
from lm19.scan.settings import ScanRange
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import FAST_SETTLE_SCALE, virtual_timebase

pytest.importorskip("PySide6")

TUBE = "6N6P"
TUBE_PA_MAX_W = 4.8
UA = ScanRange(start=40.0, stop=280.0, step=20.0)
# A two-volt grid and a swing that ends on its levels: the window holds
# exactly the three crossings 5-point needs, an edge on each end, so no
# level beyond an edge joins the fit — fewer than Chebyshev wants.
UG1 = ScanRange(start=-14.0, stop=-2.0, step=2.0)
_SETTLE_S = 0.1

UB = 250.0
RA_K = 5.0
BIAS = -6.0
# Refused by Chebyshev on this grid; computed by 5-point.
NARROW_SWING_V = 2.0
# Wide enough for Chebyshev: nothing should be substituted here.
WIDE_SWING_V = 4.0

# The fallback must hand back the 5-point number itself, not one
# merely close to it.
_SAME_NUMBER_REL = 1e-6

_SENTINEL: Dict = {"thd": 1.0}


@pytest.fixture(scope="module")
def engine() -> AmplifierEngine:
    own = SimulatorSession()
    own.set_noise(False)
    with virtual_timebase(own, settle_scale=FAST_SETTLE_SCALE):
        link = open_link(own, TUBE, "L1")
        points = run_and_stamp(link, scan_settings(
            ua=UA, ug1=UG1, is_triode=True,
            settle_s=_SETTLE_S, pa_max_w=TUBE_PA_MAX_W,
        ))
    assert points, "the scan collected nothing"
    built = AmplifierEngine()
    built.set_data(points, series_labels={}, srk=None, is_triode=True)
    return built


def _params(half_swing: float, circuit: Optional[str] = None) -> AmpParams:
    kwargs = dict(ub=UB, ra=RA_K, ug1_bias=BIAS, half_swing=half_swing,
                  series_id=0)
    if circuit is not None:
        kwargs["circuit"] = circuit
    return AmpParams(**kwargs)


def _fallback_warnings(warnings: List[Dict]) -> List[Dict]:
    return [w for w in warnings if w.get("code") == WARN_HD_FALLBACK_5POINT]


class TestTheRuleItself:
    def test_a_refusal_is_retried_and_reported(self):
        warnings: List[Dict] = []
        out, method = fallback_to_5point(
            None, HD_METHOD_CHEBYSHEV, warnings, lambda: _SENTINEL)
        assert out is _SENTINEL
        assert method == HD_METHOD_5POINT
        assert warnings == [{"code": WARN_HD_FALLBACK_5POINT,
                             "method": HD_METHOD_CHEBYSHEV}]

    def test_a_result_is_left_alone(self):
        """Negative space: nothing refused, nothing substituted."""
        warnings: List[Dict] = []
        out, method = fallback_to_5point(
            _SENTINEL, HD_METHOD_CHEBYSHEV, warnings,
            lambda: pytest.fail("the retry must not run"))
        assert out is _SENTINEL
        assert method == HD_METHOD_CHEBYSHEV
        assert warnings == []

    def test_five_point_is_not_retried_with_itself(self):
        warnings: List[Dict] = []
        out, method = fallback_to_5point(
            None, HD_METHOD_5POINT, warnings,
            lambda: pytest.fail("the retry must not run"))
        assert out is None
        assert method == HD_METHOD_5POINT
        assert warnings == []

    def test_a_second_refusal_changes_nothing(self):
        """Both methods refused: the label stays, the diagnosis speaks."""
        warnings: List[Dict] = []
        out, method = fallback_to_5point(
            None, HD_METHOD_CHEBYSHEV, warnings, lambda: None)
        assert out is None
        assert method == HD_METHOD_CHEBYSHEV
        assert warnings == []

class TestTheSingleEndedRouterUsesIt:
    def test_the_measured_window_now_yields_numbers(self, engine):
        """The case that used to end in the catch-all code."""
        view = engine.compute_working_line(_params(NARROW_SWING_V))
        assert view.hd is not None, view.hd_error
        assert view.hd["thd"] > 0.0

    def test_the_result_is_labelled_with_the_method_that_worked(self, engine):
        view = engine.compute_working_line(_params(NARROW_SWING_V))
        assert view.method_used == HD_METHOD_5POINT

    def test_the_substitution_is_reported(self, engine):
        result = engine.analyze(_params(NARROW_SWING_V))
        source = next(iter(result.per_source.values()))
        reported = _fallback_warnings(source.warnings)
        assert reported, source.warnings
        assert reported[0]["method"] == HD_METHOD_CHEBYSHEV
        assert source.method_used == HD_METHOD_5POINT

    def test_a_window_the_method_accepts_is_left_alone(self, engine):
        """Discriminates a router that always falls back."""
        view = engine.compute_working_line(_params(WIDE_SWING_V))
        assert view.method_used == HD_METHOD_CHEBYSHEV
        result = engine.analyze(_params(WIDE_SWING_V))
        source = next(iter(result.per_source.values()))
        assert not _fallback_warnings(source.warnings), source.warnings

    def test_the_fallback_number_is_the_five_point_number(self, engine):
        """Not merely non-empty: it is what 5-point would have said."""
        from lm19.amplifier.distortion import compute_distortion

        view = engine.compute_working_line(_params(NARROW_SWING_V))
        direct = compute_distortion(view.intersections, ug1_bias=BIAS,
                                    half_swing=NARROW_SWING_V, ub=UB)
        assert direct is not None
        assert view.hd["thd"] == pytest.approx(direct["thd"],
                                               rel=_SAME_NUMBER_REL)


class TestThePushPullRouterUsesItToo:
    """The twin: a rule applied in one router only is half a rule."""

    def test_the_router_calls_the_shared_rule(self, engine, monkeypatch):
        """Spy on the call site, not on the function alone."""
        import lm19.amp_figures as amp_figures

        seen: List[str] = []
        original = amp_figures.fallback_to_5point

        def spy(dist, method_used, warnings_out, retry):
            seen.append(method_used)
            return original(dist, method_used, warnings_out, retry)

        monkeypatch.setattr(amp_figures, "fallback_to_5point", spy)
        engine.analyze(_params(NARROW_SWING_V, circuit=CIRCUIT_PP))
        assert seen, "the push-pull router does not go through the rule"

    def test_the_single_ended_router_calls_it_as_well(self, engine,
                                                      monkeypatch):
        import lm19.amp_figures as amp_figures

        seen: List[str] = []
        original = amp_figures.fallback_to_5point

        def spy(dist, method_used, warnings_out, retry):
            seen.append(method_used)
            return original(dist, method_used, warnings_out, retry)

        monkeypatch.setattr(amp_figures, "fallback_to_5point", spy)
        engine.analyze(_params(NARROW_SWING_V))
        assert seen, "the single-ended router does not go through the rule"


class TestTheUserCanReadIt:
    @pytest.mark.parametrize("locale", sorted(
        path.stem for path in (PROJECT_ROOT / "locales").glob("*.json")))
    def test_the_rendered_line_names_the_methods_in_words(self, locale):
        """The method that could not, by its name in the locale, not by its
        code; and the 5-point method used instead not in English where the
        locale has a word of its own for it."""
        import i18n_setup
        from app.amplifier_report import method_label, warning_text

        english_name = i18n_setup.translator_for("en")("amp.hd_5point")
        with i18n_setup.locale_override(locale):
            rendered = warning_text({"code": WARN_HD_FALLBACK_5POINT,
                                     "method": HD_METHOD_CHEBYSHEV})
            own_name = method_label(HD_METHOD_5POINT)
            assert method_label(HD_METHOD_CHEBYSHEV) in rendered
        assert HD_METHOD_CHEBYSHEV not in rendered
        assert "%{" not in rendered
        if own_name != english_name:
            assert english_name not in rendered

    @pytest.mark.parametrize("locale", sorted(
        path.stem for path in (PROJECT_ROOT / "locales").glob("*.json")))
    def test_a_model_not_found_is_named_in_words(self, locale):
        import i18n_setup
        from app.amplifier_report import warning_text
        from app.amplifier_tab import source_label
        from lm19.amp_engine import WARN_MODEL_FALLBACK
        from lm19.constants import MODEL_TYPE_KOREN

        with i18n_setup.locale_override(locale):
            rendered = warning_text({"code": WARN_MODEL_FALLBACK,
                                     "source": MODEL_TYPE_KOREN})
            assert source_label(MODEL_TYPE_KOREN) in rendered
        assert MODEL_TYPE_KOREN not in rendered
