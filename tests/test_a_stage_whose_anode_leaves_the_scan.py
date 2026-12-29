"""A stage read off measured curves whose anode goes above their scan is told so.

With a transformer the anode swings around the supply voltage: on the half of
the cycle that cuts the tube off it stands far above it, and above the 300 V the
tester scans to. The grid levels are in the data, the curves end before the
load line meets them — and the panel advised a wider swing, or a bias nearer to
the middle, which give no figures either.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pytest

from app.amplifier_report import dist_error_html, format_source_results
from app.ra_sweep_dialog import why_no_ra_sweep
from i18n_setup import available_locales, locale_override
from lm19.amp_engine import AmplifierEngine, AmpParams, SourceResult
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    DIST_ERR_ANODE_BEYOND_SCAN,
    DIST_ERR_FEW_INTERSECTIONS,
    DIST_ERR_FOLLOWER_SPARSE,
    DIST_ERR_SPARSE_DATA,
    HD_METHOD_5POINT,
)
from lm19.config import DEFAULT_LIMITS
from lm19.constants import MODEL_TYPE_KOREN, MW_PER_W, SOURCE_MEASUREMENTS
from lm19.tube_sim import load_model

SCREEN_V = 250.0
SCAN_TOP_V = 300.0
# an EL84 with a transformer: at rest near 250 V, 5.2 kOhm for the signal
STAGE = dict(circuit=CIRCUIT_SE_XFMR, ub=250.0, ra=5.2, ra_dc=0.2, ug1_bias=-7.3)


def _scan(top: float = SCAN_TOP_V, step: float = 1.0, lowest: float = -14.0,
          pa_w: float = np.inf) -> List[Dict]:
    """... each curve up to ``pa_w`` of anode dissipation."""
    model = load_model("EL84")
    points = [{"ua": float(ua), "ug1": float(level), "ug2": SCREEN_V, "series_id": 0,
               "ia": round(model.ia(float(ua), float(level), SCREEN_V), 3),
               "ig2": round(model.ig2(float(ua), float(level), SCREEN_V), 3)}
              for level in np.arange(lowest, -0.99, step)
              for ua in (*range(10, int(top), 10), top)]
    return [p for p in points if p["ua"] * p["ia"] <= pa_w * MW_PER_W]


def _params(**changed: object) -> AmpParams:
    return AmpParams(**{**STAGE, **dict(
        ug2_filter=SCREEN_V, series_id=0, hd_method=HD_METHOD_5POINT, pa_max=100.0,
        amp_steps=2, ra_steps=2, sources=[SOURCE_MEASUREMENTS]), **changed})


def _analysed(points: List[Dict], source: str = SOURCE_MEASUREMENTS,
              **changed: object) -> SourceResult:
    engine = AmplifierEngine()
    engine.set_data(points, is_triode=False, series_models={1: load_model("EL84")},
                    series_model_parents={1: 0})
    result = engine.analyze(_params(sources=[source], **changed))
    return result.per_source[source]


class TestTheReason:

    def test_is_the_scan_with_the_volts_it_lacks(self) -> None:
        told = _analysed(_scan())
        assert told.dist is None and told.dist_error == DIST_ERR_ANODE_BEYOND_SCAN
        needed, taken, lacks = (float(told.dist_error_params[key])
                                for key in ("ua", "ua_max", "volts"))
        assert taken == SCAN_TOP_V and lacks == needed - taken > 0

    @pytest.mark.parametrize("swing", [None, 3.0])
    def test_and_a_scan_that_far_gives_the_figures(
            self, swing: Optional[float]) -> None:
        """The advice, followed: the same tube scanned to the voltage told
        has them, and scanned to less has not."""
        told = _analysed(_scan(), half_swing=swing)
        needed = float(told.dist_error_params["ua"])
        # (the curves are continued by the slope they end with, the tube
        # bends a little)
        far_enough = _analysed(_scan(top=needed + 5.0), half_swing=swing)
        assert far_enough.dist is not None
        if swing is not None:
            assert far_enough.dist["half_swing"] == pytest.approx(swing)
        halfway = (needed + SCAN_TOP_V) / 2.0
        short = _analysed(_scan(top=halfway), half_swing=swing)
        assert (short.dist is None
                or short.dist["half_swing"] < (swing or np.inf))

    def test_so_does_a_model_and_a_lower_supply(self) -> None:
        assert _analysed(_scan(), source=MODEL_TYPE_KOREN).dist is not None
        assert _analysed(_scan(), ub=190.0).dist is not None

    def test_the_wider_the_signal_the_more_it_lacks(self) -> None:
        lacks = [float(_analysed(_scan(), half_swing=swing).dist_error_params["volts"])
                 for swing in (1.5, 3.0, 5.0)]
        assert lacks == sorted(lacks) and lacks[0] < lacks[-1]

    def test_a_resistor_fed_from_above_the_scan_is_told_the_same(self) -> None:
        """Its anode does not go above the supply — here 60 V above the last
        reading."""
        told = _analysed(_scan(), circuit=CIRCUIT_SE, ub=360.0, ra=5.0,
                         ug1_bias=-12.5)
        assert told.dist_error == DIST_ERR_ANODE_BEYOND_SCAN
        assert SCAN_TOP_V < float(told.dist_error_params["ua"]) <= 360.0


    def test_so_is_one_whose_curve_its_limit_has_cut_short(self) -> None:
        """The cold curves were taken to the top, the hot one ends where the
        tube reached its dissipation: it is its own end that counts."""
        told = _analysed(_scan(pa_w=6.0), circuit=CIRCUIT_SE, ub=300.0, ra=3.0,
                         ug1_bias=-7.0, half_swing=2.0)
        assert told.dist_error == DIST_ERR_ANODE_BEYOND_SCAN
        needed, taken = (float(told.dist_error_params[key]) for key in ("ua", "ua_max"))
        assert taken < needed < SCAN_TOP_V


class TestAnyOtherReasonStays:

    def test_levels_too_far_apart(self) -> None:
        """Every curve is met inside its scan: a finer scan is the advice."""
        told = _analysed(_scan(step=4.0, lowest=-13.0), circuit=CIRCUIT_SE,
                         ub=250.0, ra=3.0, ug1_bias=-5.0, half_swing=2.0)
        assert told.dist_error == DIST_ERR_SPARSE_DATA

    def test_a_line_that_meets_no_curves_at_all(self) -> None:
        told = _analysed(_scan(lowest=-2.0), ub=100.0, ug1_bias=-1.5)
        assert told.dist_error == DIST_ERR_FEW_INTERSECTIONS

    def test_a_follower(self) -> None:
        """On its drive axis the levels stand far apart whatever the scan."""
        told = _analysed(_scan(step=4.0, lowest=-13.0), circuit=CIRCUIT_CF,
                         cf_rk=5.0, cf_rl=5.0, half_swing=3.0)
        assert told.dist_error == DIST_ERR_FOLLOWER_SPARSE


class TestWhereItIsSaid:

    @pytest.mark.parametrize("locale", available_locales())
    def test_on_the_panel(self, locale: str) -> None:
        told = _analysed(_scan())
        with locale_override(locale):
            text = format_source_results(told, pa_max=12.0)
        for figure in (*(told.dist_error_params[key] for key in ("ua", "ua_max", "volts")),
                       f"{DEFAULT_LIMITS['ua_max']:g}"):
            assert f"{figure} " in text
        assert "%{" not in text and DIST_ERR_ANODE_BEYOND_SCAN not in text

    def test_by_the_load_sweep_of_the_plots(self) -> None:
        """Its dialog gives the reason of the panel."""
        points = _scan()
        told = _analysed(points)
        assert why_no_ra_sweep(
            _params(), points, None, None, []) == dist_error_html(
                told.dist_error, told.dist_error_params)
