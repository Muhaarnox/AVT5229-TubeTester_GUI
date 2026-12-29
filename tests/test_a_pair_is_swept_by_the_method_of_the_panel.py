"""The curves of a pair over its swing and over its load are of the figures beside them.

A pair has one method and one set of figures. Its sweeps were read by five ordinates
whatever that method was: those know nothing of the fifth harmonic, and where the third
one passes zero the plot said 0.04 % beside the 0.43 of the panel, the sweep of the load
found its least distortion there, and a harmonic nobody had read was drawn at zero.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pyqtgraph as pg
import pytest

from app import ra_sweep_dialog
from app.amplifier_report import method_label
from app.amplifier_tab import AmplifierTab
from i18n_setup import t
from lm19 import amplifier
from lm19.amp_engine import AmplifierEngine, AmpParams, AnalysisResult
from lm19.amplifier import read_sweep_at
from lm19.amplifier.constants import (
    CIRCUIT_PP, CIRCUIT_SE_XFMR, HD_METHOD_5POINT, HD_METHOD_AUTO, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT,
)
from lm19.constants import MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS
from lm19.tube_sim import quick_pentode

SCAN, UB, BIAS, SWING, RAA, SCREEN_V = 0, 250.0, -10.0, 4.0, 8.0, 200.0
# Of the current of this tube round its bias, mA: per volt, per its cube and its fifth
# power. At a swing of 4 V the last two leave no third harmonic, and a fifth of 1 %.
PER_VOLT, PER_FIFTH = 5.0, 0.003125
PER_CUBE = -5.0 / 4.0 * PER_FIFTH * SWING ** 2


def _harmonics(swing: float) -> Dict[str, float]:
    """The third and the fifth harmonic of a pair of them, per cent."""
    first = PER_VOLT * swing + 0.75 * PER_CUBE * swing ** 3 + 0.625 * PER_FIFTH * swing ** 5
    third = PER_CUBE * swing ** 3 / 4.0 + 5.0 / 16.0 * PER_FIFTH * swing ** 5
    fifth = PER_FIFTH * swing ** 5 / 16.0
    return {"hd3": abs(third / first) * 100.0, "hd5": abs(fifth / first) * 100.0}


def scan(step: float = 1.0) -> List[Dict]:
    """A pentode far above its knee: the load has no say in what it distorts."""
    return [{"ua": float(ua), "ug1": float(ug1), "ug2": SCREEN_V, "ig2": 4.0, "series_id": SCAN,
             "ia": 40.0 + PER_VOLT * (ug1 - BIAS) + PER_CUBE * (ug1 - BIAS) ** 3 + PER_FIFTH * (ug1 - BIAS) ** 5}
            for ug1 in np.arange(BIAS - 6.0, BIAS + 6.0 + step / 2.0, step) for ua in range(0, 501, 25)]


def _params(**more: Any) -> AmpParams:
    asked: Dict[str, Any] = dict(
        circuit=CIRCUIT_PP, ub=UB, ug1_bias=BIAS, half_swing=SWING, pp_raa=RAA, pp_ra_dc=0.0, series_id=SCAN,
        ug2_filter=SCREEN_V, hd_method=HD_METHOD_AUTO, amp_steps=12, sources=[SOURCE_MEASUREMENTS])
    return AmpParams(**{**asked, **more})


def _analysed(step: float = 1.0, **more: Any) -> AnalysisResult:
    engine = AmplifierEngine()
    engine.set_data(scan(step), is_triode=False)
    return engine.analyze(_params(**more))


BY_METHOD = [(HD_METHOD_AUTO, 1.0), (HD_METHOD_CHEBYSHEV, 1.0), (HD_METHOD_5POINT, 0.0)]


@pytest.mark.parametrize("method, share_of_the_fifth", BY_METHOD)
def test_over_the_swing(method: str, share_of_the_fifth: float) -> None:
    result = _analysed(hd_method=method)
    panel, rows = result.pp_dist, result.per_source[SOURCE_MEASUREMENTS].sweep_amp
    assert _harmonics(SWING)["hd3"] == pytest.approx(0.0, abs=1e-9) and _harmonics(SWING)["hd5"] == pytest.approx(1.0, abs=0.1)
    assert panel["thd"] == pytest.approx(share_of_the_fifth * _harmonics(SWING)["hd5"], abs=0.02)
    beside = read_sweep_at(rows, "half_swing", SWING)
    assert beside["thd"] == pytest.approx(panel["thd"], abs=0.03)
    # ... and off the swing of the panel: what the tube does there (read between
    # the levels at the ends of that swing)
    wide = rows[-1]
    of_the_law = _harmonics(wide["half_swing"])
    assert wide["hd3"] == pytest.approx(of_the_law["hd3"], rel=0.1)
    assert (wide["hd5"] is None) == (method == HD_METHOD_5POINT)
    assert method == HD_METHOD_5POINT or wide["hd5"] == pytest.approx(of_the_law["hd5"], rel=0.1)


# ── the sweep of the load, in its window ──

def _swept(params: AmpParams, points: List[Dict]) -> ra_sweep_dialog._Sweep:
    sweep = ra_sweep_dialog._Sweep.of(points, params)
    sweep.run(ra_sweep_dialog._Range(RAA - 2.0, RAA + 2.0, 5), ())
    return sweep


@pytest.mark.parametrize("method, read_by, share_of_the_fifth", [
    (HD_METHOD_AUTO, HD_METHOD_CHEBYSHEV, 1.0), (HD_METHOD_CHEBYSHEV, HD_METHOD_CHEBYSHEV, 1.0),
    (HD_METHOD_5POINT, HD_METHOD_5POINT, 0.0), (HD_METHOD_DFT, HD_METHOD_5POINT, 0.0)])
def test_over_the_load(method: str, read_by: str, share_of_the_fifth: float) -> None:
    sweep = _swept(_params(hd_method=method), scan())
    assert sweep.read_by == read_by and len(sweep.rows) == 5
    for row in sweep.rows:
        assert row["thd"] == pytest.approx(share_of_the_fifth * _harmonics(SWING)["hd5"], abs=0.02)


@pytest.mark.parametrize("gives, read_by, asked", [
    ((HD_METHOD_CHEBYSHEV, HD_METHOD_5POINT), HD_METHOD_CHEBYSHEV, [HD_METHOD_CHEBYSHEV]),
    ((HD_METHOD_5POINT,), HD_METHOD_5POINT, [HD_METHOD_CHEBYSHEV, HD_METHOD_5POINT])])
def test_where_the_one_gives_nothing_the_other_reads_and_is_named(
        monkeypatch: pytest.MonkeyPatch, gives: Tuple[str, ...], read_by: str, asked: List[str]) -> None:
    """... as the panel does it; what the first left out is no count of the second."""
    told: List[str] = []

    def sweep_ra_pp(*_a: Any, hd_method: str, left_out: List[str], **_k: Any) -> List[Dict]:
        told.append(hd_method)
        left_out.append("held")
        return [{"ra": RAA, "thd": 1.0, "hd2": 0.0, "hd3": 1.0, "pout_mw": 900.0,
                 "half_swing": SWING}] if hd_method in gives else []

    monkeypatch.setattr(amplifier, "sweep_ra_pp", sweep_ra_pp)
    sweep = _swept(_params(), scan())
    assert (told, sweep.read_by, sweep.left_out) == (asked, read_by, ["held"])
    title = sweep.method()
    assert method_label(read_by) in title
    others = {HD_METHOD_CHEBYSHEV, HD_METHOD_5POINT} - {read_by}
    assert not any(method_label(other) in title for other in others)


# ── a harmonic nobody has read ──

def _drawn(result: AnalysisResult, plot: str) -> Tuple[Dict[str, pg.PlotDataItem], List[str]]:
    """The curves of a plot of the tab by their names, and the lines of its legend."""
    tab = AmplifierTab()
    tab.render(result)
    items = getattr(tab, plot).getPlotItem()
    found = {item.name(): item for item in items.listDataItems() if item.name()}
    return found, [label.text for _sample, label in items.legend.items]


@pytest.mark.parametrize("key", ["hd4", "hd5"])
def test_has_a_gap_in_its_curve_and_no_zero(qapp: Any, key: str) -> None:
    """The levels in a small swing do not allow the fifth: its curve lay on zero there,
    and leapt to the figure where they do."""
    result = _analysed(circuit=CIRCUIT_SE_XFMR, ra=5.0, show_hd45=True, half_swing=5.0)
    rows = result.per_source[SOURCE_MEASUREMENTS].sweep_amp
    assert {row[key] is None for row in rows} == {True, False}
    curves, _legend = _drawn(result, "thd_pout_plot")
    drawn = curves[t(f"amp.legend_{key}")].getOriginalDataset()[1]
    assert [np.isnan(value) for value in drawn] == [row[key] is None for row in rows]


@pytest.mark.parametrize("plot", ["thd_pout_plot", "hd_ra_plot"])
@pytest.mark.parametrize("step, method, why", [
    (1.0, HD_METHOD_5POINT, "amp.legend_not_read_5point"), (2.0, HD_METHOD_CHEBYSHEV, "amp.legend_not_read_few_levels")])
def test_nowhere_read_it_says_why(qapp: Any, plot: str, step: float, method: str, why: str) -> None:
    """The box was ticked, and nothing came of it without a word."""
    asked = dict(circuit=CIRCUIT_SE_XFMR, ra=5.0, half_swing=3.0, hd_method=method)
    result = _analysed(step, show_hd45=True, **asked)
    rows = getattr(result.per_source[SOURCE_MEASUREMENTS], {"thd_pout_plot": "sweep_amp", "hd_ra_plot": "sweep_ra"}[plot])
    unread = [key for key in ("hd4", "hd5") if all(row[key] is None for row in rows)]
    assert "hd5" in unread
    _curves, legend = _drawn(result, plot)
    assert [line for line in legend if line in {t(why, name=t(f"amp.legend_{key}")) for key in ("hd4", "hd5")}] == [
        t(why, name=t(f"amp.legend_{key}")) for key in unread]
    _curves, unasked = _drawn(_analysed(step, show_hd45=False, **asked), plot)
    assert not any(t(f"amp.legend_{key}") in line for line in unasked for key in ("hd4", "hd5"))


def test_one_that_is_none_is_drawn_at_zero(qapp: Any) -> None:
    """The fourth harmonic of a pair of tubes alike cancels: on their model it was read
    as none, and the box "HD4, HD5" drew the fifth one alone without a word."""
    model, points = quick_pentode("EL84")
    engine = AmplifierEngine()
    engine.set_data([dict(p, series_id=SCAN) for p in points], is_triode=False,
                    series_models={1: model}, series_model_parents={1: SCAN})
    result = engine.analyze(_params(
        hd_method=HD_METHOD_DFT, show_hd45=True, sources=[MODEL_TYPE_KOREN], ug2_filter=points[0]["ug2"]))
    curves, _legend = _drawn(result, "thd_pout_plot")
    fourth, fifth = (curves[t(f"amp.legend_{key}")].getOriginalDataset()[1] for key in ("hd4", "hd5"))
    assert np.abs(fourth).max() < 1e-6 and np.nanmax(fifth) > 0.01 and len(fourth) == len(fifth) > 3
