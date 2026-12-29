"""The swing plot of a pair says from where on a tube takes more than its card allows.

In class AB a tube is hotter at work than at rest. The curves of an EL34 with a
card of 25 W went on to a swing where it took 40, and nothing on the plot said so.
Nor did it for a screen over its limit; and a pair over its card before there is any
signal looked cleaner than one that a wide swing takes there.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pyqtgraph as pg
import pytest

from app.amplifier_tab import AmplifierTab
from lm19.plot_style import COLOR_PA, COLOR_PG2
from i18n_setup import t
from lm19.amp_engine import AmplifierEngine, AmpParams, AnalysisResult
from lm19.amplifier import SCREENS_OF_A_PAIR, read_sweep_at, swing_over_the_card
from lm19.amplifier.constants import CIRCUIT_PP, CIRCUIT_SE_XFMR, HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT
from lm19.amplifier.distortion import KEY_IQ_TUBE_B, KEY_PA_AVG_TUBE_B
from lm19.constants import SOURCE_MEASUREMENTS
from tests.test_what_is_read_under_a_signal import OTHER_PENTODE, OTHER_TRIODE, PENTODE, TRIODE

BIAS, RAA = -15.0, 6.0
SCREEN_V = 200.0


@pytest.fixture(scope="module")
def engine() -> AmplifierEngine:
    made = AmplifierEngine()
    made.set_data(TRIODE.scan(1, 560.0, -40.0, 1.0) + OTHER_TRIODE.scan(2, 560.0, -40.0, 1.0),
                  is_triode=True, series_models={9: TRIODE}, series_model_parents={9: 1})
    return made


def _asked(**more: Any) -> AmpParams:
    asked: Dict[str, Any] = dict(
        circuit=CIRCUIT_PP, ub=250.0, ug1_bias=BIAS, half_swing=6.0, pp_raa=RAA, pp_ra_dc=0.1, series_id=1,
        hd_method=HD_METHOD_CHEBYSHEV, amp_steps=20, sources=[SOURCE_MEASUREMENTS])
    return AmpParams(**{**asked, **more})


PA, PG2 = "Pa max", "Pg2 max"


def _marked(result: AnalysisResult, qapp: Any, limit: str = PA) -> List[float]:
    """Where the lines of a limit stand, and that the legend names each."""
    tab = AmplifierTab()
    tab.render(result)
    color = pg.mkColor({PA: COLOR_PA, PG2: COLOR_PG2}[limit])
    lines = [item.value() for item in tab.thd_pout_plot.getPlotItem().items
             if isinstance(item, pg.InfiniteLine) and item.pen.color() == color]
    words = {t("amp.legend_over_the_card", limit=limit, swing=f"{at:.1f}") if at > 0.0
             else t("amp.legend_over_the_card_at_rest", limit=limit) for at in lines}
    named = [label.text for _sample, label in tab.thd_pout_plot.getPlotItem().legend.items if label.text in words]
    assert len(named) == len(lines)
    tab.close()
    return lines


@pytest.mark.parametrize("method", [HD_METHOD_5POINT, HD_METHOD_DFT])
@pytest.mark.parametrize("two", [False, True])
def test_the_line_stands_where_the_card_is_passed(engine: AmplifierEngine, qapp: Any, method: str, two: bool) -> None:
    asked = dict(hd_method=method)
    if two:
        asked.update(pp_matched=False, pp_tube_b_sid=2)
    elif method == HD_METHOD_DFT:
        asked.update(sources=[TRIODE.model_type])
    shown = engine.analyze(_asked(**asked, half_swing=10.0)).pp_dist
    hotter = KEY_PA_AVG_TUBE_B if two else "pa_avg_mw"
    # the card is passed at the swing of 10 V: a limit of what the tube takes there
    card = {"pa_max_b" if two else "pa_max": shown[hotter] / 1000.0}
    lines = _marked(engine.analyze(_asked(**asked, **{"pa_max": 100.0, **card})), qapp)
    assert lines == [pytest.approx(10.0, abs=0.15)]


@pytest.fixture(scope="module")
def pentodes() -> AmplifierEngine:
    made = AmplifierEngine()
    made.set_data(PENTODE.scan(1, 560.0, -24.0, 1.0, SCREEN_V) + OTHER_PENTODE.scan(2, 560.0, -24.0, 1.0, SCREEN_V),
                  is_triode=False, series_models={9: PENTODE}, series_model_parents={9: 1})
    return made


@pytest.mark.parametrize("method", [HD_METHOD_5POINT, HD_METHOD_DFT])
@pytest.mark.parametrize("two", [False, True])
def test_and_where_the_screen_passes_its_own(pentodes: AmplifierEngine, qapp: Any, method: str, two: bool) -> None:
    asked = dict(hd_method=method, ug1_bias=-10.0, half_swing=8.0, pp_raa=8.0, ug2_filter=SCREEN_V)
    if two:
        asked.update(pp_matched=False, pp_tube_b_sid=2)
    elif method == HD_METHOD_DFT:
        asked.update(sources=[PENTODE.model_type])
    shown = pentodes.analyze(_asked(**asked))
    (source,) = shown.per_source.values()
    # the row at the swing of the panel says what the panel does of either screen
    beside = read_sweep_at(source.sweep_amp, "half_swing", 8.0)
    of_the_panel = [source.pg2_signal_mw, source.pg2_b_signal_mw]
    assert [beside.get(key) for key in SCREENS_OF_A_PAIR] == [
        pytest.approx(mw, rel=0.02) if mw else None for mw in of_the_panel]
    assert (of_the_panel[1] is not None) == two and source.pg2_signal_mw > 1.1 * source.pg2_mw
    hotter = of_the_panel[1 if two else 0]
    # 100 W is the limit of nobody
    card = {"pg2_max_b" if two else "pg2_max": hotter / 1000.0}
    result = pentodes.analyze(_asked(**asked, **{"pa_max": 100.0, "pg2_max": 100.0, **card}))
    assert _marked(result, qapp, PG2) == [pytest.approx(8.0, abs=0.3)] and _marked(result, qapp) == []


@pytest.mark.parametrize("limit, card", [(PA, "pa_max"), (PG2, "pg2_max")])
@pytest.mark.parametrize("two", [False, True])
def test_one_that_is_passed_at_rest_is_marked_there(pentodes: AmplifierEngine, qapp: Any, limit: str, card: str,
                                                    two: bool) -> None:
    """... by what the tube takes at rest, not at the first swing of the curves:
    a little over it is passed between the two."""
    asked = dict(hd_method=HD_METHOD_5POINT, ug1_bias=-10.0, half_swing=8.0, pp_raa=8.0, ug2_filter=SCREEN_V,
                 **(dict(pp_matched=False, pp_tube_b_sid=2) if two else {}))
    shown = pentodes.analyze(_asked(**asked))
    (source,), dist = shown.per_source.values(), shown.pp_dist
    iq_ma = dist[KEY_IQ_TUBE_B if two else "iq_per_tube"]
    at_rest_w = {PA: iq_ma * (250.0 - 0.1 * iq_ma), PG2: source.pg2_b_mw if two else source.pg2_mw}[limit] / 1000.0
    first = source.sweep_amp[0]["half_swing"]

    def lines(share: float) -> List[float]:
        limits = {"pa_max": 100.0, "pg2_max": 100.0, card + ("_b" if two else ""): share * at_rest_w}
        return _marked(pentodes.analyze(_asked(**asked, **limits)), qapp, limit)

    assert lines(0.99) == [0.0]
    a_little_over, = lines(1.0005)
    assert 0.0 < a_little_over < 2.0 * first


@pytest.mark.parametrize("more", [dict(pa_max=100.0), dict(pa_max=0.0), dict(circuit=CIRCUIT_SE_XFMR, pa_max=1.0)])
def test_there_is_none_without_a_limit_passed(engine: AmplifierEngine, qapp: Any, more: Dict) -> None:
    """... nor of a single tube, that is hottest at rest."""
    assert _marked(engine.analyze(_asked(**more)), qapp) == []


ROWS = [{"half_swing": 1.0 * at, "pa_avg_mw": 1000.0 * watts, KEY_PA_AVG_TUBE_B: of_b and 1000.0 * of_b}
        for at, watts, of_b in ((1, 4.0, 6.0), (2, 4.5, 6.0), (4, 6.5, 9.0), (6, 9.0, 12.0))]


@pytest.mark.parametrize("limits, swing", [
    ((5.5, 0.0), 3.0), ((100.0, 7.5), 3.0), ((8.0, 7.5), 3.0), ((5.5, 10.5), 3.0), ((9.0, 9.0), 4.0),
    ((100.0, 100.0), None), ((0.0, 0.0), None)])
def test_of_two_tubes_the_first_one_over_its_own_card_counts(limits: tuple, swing: Optional[float]) -> None:
    found = swing_over_the_card(ROWS, tuple(1000.0 * watts for watts in limits))
    assert found == (None if swing is None else pytest.approx(swing))


@pytest.mark.parametrize("limits, at_rest, swing", [
    ((3.0, 100.0), (None, None), 1.0),          # nobody knows of the rest: from the first swing told
    ((3.0, 100.0), (3.5, None), 0.0), ((100.0, 5.0), (3.5, 5.5), 0.0),
    ((3.0, 100.0), (2.0, None), 0.5), ((100.0, 5.5), (3.5, 5.0), 0.5),
    ((3.0, 100.0), (3.0, None), 0.0)])          # (at the limit, and over it with any signal)
def test_from_the_rest_on(limits: tuple, at_rest: Tuple[Optional[float], ...], swing: float) -> None:
    found = swing_over_the_card(ROWS, tuple(1000.0 * watts for watts in limits),
                                at_rest_mw=tuple(watts and 1000.0 * watts for watts in at_rest))
    assert found == pytest.approx(swing)


def test_each_electrode_by_its_own_columns() -> None:
    rows = [{**row, **dict(zip(SCREENS_OF_A_PAIR, (0.1 * row["pa_avg_mw"], None)))} for row in ROWS]
    assert swing_over_the_card(rows, (550.0, 100.0), SCREENS_OF_A_PAIR) == pytest.approx(3.0)
    assert swing_over_the_card(ROWS, (550.0, 100.0), SCREENS_OF_A_PAIR) is None


def test_a_matched_pair_has_one_tube_to_ask() -> None:
    rows = [{**row, KEY_PA_AVG_TUBE_B: None} for row in ROWS]
    assert swing_over_the_card(rows, (5500.0, 100.0)) == pytest.approx(3.0)
