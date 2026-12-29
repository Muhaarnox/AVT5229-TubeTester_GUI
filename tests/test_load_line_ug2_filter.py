"""Working-line Ug2 filter in pentode mode.

The old tool (overlays.draw_load_line + plot-side spins) is removed —
the Ug2 slice is now guaranteed by the single engine path: both full
Analyze and the live layer (compute_working_line) filter
intersections by params.ug2_filter. The pins below discriminate
screen-level merging.
"""


import pytest

from lm19.amp_engine import AmplifierEngine, AmpParams

# The scan: straight curves, the grid moves the current by 8 mA per volt
# and the anode by 0.01 mA per volt. Current at Ug1 = -2 V and Ua = 0 at
# each screen level, mA: the screen draws it, so 250 V gives half as much
# again as 200 V.
CURRENT_AT_SCREEN = {200.0: 24.0, 250.0: 36.0}
GRID_LEVELS = (-3.0, -2.0, -1.0)
S_MA_V = 8.0
ANODE_SLOPE_MA_V = 0.01
UB = 300.0
RA = 5.0


def _pt(ua, ug1, ia, ug2, series_id=0):
    return {"ua": ua, "ug1": ug1, "ia": ia, "ug2": ug2,
            "ig2": 0.1, "uh": 6.3, "ih": 0.3, "series_id": series_id}


def _multi_ug2_points():
    """Two screen levels with DIFFERENT currents — merging the levels
    changes the intersections (non-symmetric data)."""
    return [_pt(float(ua), ug1,
                ia + S_MA_V * (ug1 + 2.0) + ANODE_SLOPE_MA_V * ua, ug2)
            for ua in range(0, 301, 10) for ug1 in GRID_LEVELS
            for ug2, ia in CURRENT_AT_SCREEN.items()]


def _engine():
    eng = AmplifierEngine()
    eng.set_data(_multi_ug2_points(), series_labels={}, srk=None,
                 is_triode=False)
    return eng


class TestWorkingLineUg2Filter:

    def _params(self, ug2_filter):
        return AmpParams(ub=UB, ra=RA, ug1_bias=-2.0,
                         half_swing=0.8, ug2_filter=ug2_filter)

    @pytest.mark.parametrize("ug2", sorted(CURRENT_AT_SCREEN))
    def test_filter_selects_slice(self, ug2):
        """The crossings are those of the curves of the level asked for
        and of no other: on (Ub - Ua) / Ra, worked out by hand."""
        view = _engine().compute_working_line(self._params(ug2))
        crossings = {round(p["ug1"], 1): p["ua"] for p in view.intersections}
        assert crossings == pytest.approx({
            ug1: (UB / RA - CURRENT_AT_SCREEN[ug2] - S_MA_V * (ug1 + 2.0))
            / (ANODE_SLOPE_MA_V + 1.0 / RA) for ug1 in GRID_LEVELS})

    def test_analyze_and_live_agree_on_filtered_slice(self):
        """Single path: full Analyze and the live layer give the same
        intersections under the same filter (routing cannot diverge)."""
        eng = _engine()
        p = self._params(250.0)
        live = eng.compute_working_line(p)
        full = eng.analyze(p).working_line
        assert [i["ua"] for i in live.intersections] ==             [i["ua"] for i in full.intersections]
