"""A stage whose load line crosses too few curves says so.

With fewer than three crossings there is nothing to work figures out
of. The analysis used to stop there without a reason, and the panel
showed the phrase it keeps for causes unknown. The usual case is a
transformer stage on measured curves: its signal line runs through the
rest point near the supply voltage and above it, where a scan that ends
at the supply has nothing.
"""

from __future__ import annotations

from typing import Dict, List

import pytest

from app.amplifier_report import format_source_results
from i18n_setup import t
from lm19.amp_engine import AmplifierEngine, AmpParams
from lm19.amplifier.constants import (
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    DIST_ERR_FEW_INTERSECTIONS,
    HD_METHOD_5POINT,
)
from lm19.constants import MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS
from lm19.tube_sim import quick_pentode

pytestmark = [pytest.mark.smoke_analysis]

MODEL = quick_pentode("EL84")[0]
SCREEN_V = 250.0
SCANNED_TO_V = 250
LEVELS = [round(-14.0 + k, 1) for k in range(13)]
GENERIC = "amp.analysis_failed"
SPECIFIC = "amp.dist_err_few_intersections_range"
PLAIN = "amp.dist_err_few_intersections"


def _scan(levels: List[float]) -> List[Dict]:
    """A scan that ends at the supply voltage of the stage."""
    return [{"ua": float(ua), "ug1": level, "ug2": SCREEN_V, "series_id": 0,
             "ia": MODEL.ia(float(ua), level, SCREEN_V),
             "ig2": MODEL.ig2(float(ua), level, SCREEN_V)}
            for level in levels for ua in range(0, SCANNED_TO_V + 1, 10)]


def _source(source: str, levels: List[float], **stage: object):
    engine = AmplifierEngine()
    engine.set_data(_scan(levels), is_triode=False,
                    series_models={1: MODEL}, series_model_parents={1: 0})
    result = engine.analyze(AmpParams(
        hd_method=HD_METHOD_5POINT, series_id=0, sources=[source],
        ug2_filter=SCREEN_V, pa_max=100.0, amp_steps=2, ra_steps=2, **stage))
    return result.per_source[source]


# biased near the hot end of the scan: every colder curve is crossed
# above the supply, where the scan has nothing
XFMR_NEAR_THE_TOP = dict(circuit=CIRCUIT_SE_XFMR, ub=250.0, ra=5.2,
                         ra_dc=0.07, ug1_bias=-2.5)


class TestTheReasonIsNamed:

    def test_a_transformer_stage_on_curves_that_end_at_the_supply(
            self) -> None:
        source = _source(SOURCE_MEASUREMENTS, LEVELS, **XFMR_NEAR_THE_TOP)
        assert source.dist is None
        assert source.dist_error == DIST_ERR_FEW_INTERSECTIONS
        crossed = int(source.dist_error_params["n"])
        assert 0 <= crossed < 3
        assert source.dist_error_params["ua_max"] == str(SCANNED_TO_V)

    def test_the_voltage_is_that_of_the_screen_level_analysed(self) -> None:
        """Another screen level of the scan was taken further: it is not
        the one the line was laid on."""
        engine = AmplifierEngine()
        further = [dict(p, ug2=200.0, ua=p["ua"] * 2.0)
                   for p in _scan(LEVELS)]
        engine.set_data(_scan(LEVELS) + further, is_triode=False)
        result = engine.analyze(AmpParams(
            hd_method=HD_METHOD_5POINT, series_id=0,
            sources=[SOURCE_MEASUREMENTS], ug2_filter=SCREEN_V,
            pa_max=100.0, amp_steps=2, ra_steps=2, **XFMR_NEAR_THE_TOP))
        source = result.per_source[SOURCE_MEASUREMENTS]
        assert source.dist_error_params["ua_max"] == str(SCANNED_TO_V)

    def test_two_measured_levels_are_too_few_for_any_stage(self) -> None:
        source = _source(SOURCE_MEASUREMENTS, [-8.0, -6.0],
                         circuit=CIRCUIT_SE, ub=250.0, ra=5.0, ug1_bias=-7.0)
        assert source.dist is None
        assert source.dist_error == DIST_ERR_FEW_INTERSECTIONS
        assert source.dist_error_params == {
            "n": "2", "ua_max": str(SCANNED_TO_V)}

    def test_a_model_is_not_held_to_the_end_of_the_scan(self) -> None:
        """Its crossings are searched beyond the scan: where it finds
        too few, the scan is not what ran out."""
        source = _source(MODEL_TYPE_KOREN, [-8.0, -6.0],
                         circuit=CIRCUIT_SE, ub=250.0, ra=5.0, ug1_bias=-7.0)
        assert source.dist is None
        assert source.dist_error == DIST_ERR_FEW_INTERSECTIONS
        assert not source.dist_error_params

    def test_a_stage_that_is_crossed_enough_has_no_such_reason(self) -> None:
        source = _source(SOURCE_MEASUREMENTS, LEVELS, circuit=CIRCUIT_SE,
                         ub=250.0, ra=5.0, ug1_bias=-7.0, half_swing=3.0)
        assert source.dist is not None and source.dist_error is None


class TestThePanelSaysIt:

    def test_on_measured_curves(self) -> None:
        source = _source(SOURCE_MEASUREMENTS, LEVELS, **XFMR_NEAR_THE_TOP)
        html = format_source_results(source, 12.0, SCREEN_V)
        assert t(SPECIFIC, **source.dist_error_params) in html
        assert t(GENERIC) not in html
        assert f"{SCANNED_TO_V} V" in html and "%{" not in html

    def test_on_a_model(self) -> None:
        source = _source(MODEL_TYPE_KOREN, [-8.0, -6.0],
                         circuit=CIRCUIT_SE, ub=250.0, ra=5.0, ug1_bias=-7.0)
        html = format_source_results(source, 12.0, SCREEN_V)
        assert t(PLAIN) in html and t(GENERIC) not in html
