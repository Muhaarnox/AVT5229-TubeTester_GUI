"""With the screen on the anode the current of the screen goes through the load
of a stage as well.

The curves are those of the anode: a stage computed on them alone rested a
tenth or a quarter lower than it does, and gave as much less. The oracle: a tube
whose screen takes a fixed share of its anode's current is, for its load, the
triode that draws both.
"""
from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

import lm19.ltspice_verify as ltspice_verify
from app.amplifier_tab import AmplifierTab
from app.export_manager import spice_file_notes
from i18n_setup import t
from lm19.amp_engine import AmplifierEngine, AmpParams
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    OPT_TARGET_MAX_POUT,
)
from lm19.amplifier.distortion import grid_cathode_voltage, load_per_anode
from lm19.constants import (
    MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_KOREN,
    SOURCE_MEASUREMENTS,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.optimizer import (
    OptimizerConstraints,
    OptPoint,
    optimize_measurements,
    optimize_model,
    refine_optimum,
)
from lm19.spice_export import export_spice_from_model, fit_and_export_spice
from lm19.tube_sim import quick_triode

SHARE = 0.15
SERIES, FITTED = 0, 1
STAGES: Dict[str, Dict[str, Any]] = {
    CIRCUIT_SE: dict(ub=250.0, ra=20.0, ug1_bias=-8.0, half_swing=4.0),
    CIRCUIT_SE_XFMR: dict(ub=250.0, ra=20.0, ra_dc=0.5, ug1_bias=-10.0, half_swing=6.0),
    CIRCUIT_PP: dict(ub=250.0, pp_raa=40.0, pp_ra_dc=0.3, ug1_bias=-9.0, half_swing=6.0),
    CIRCUIT_CF: dict(ub=250.0, cf_rk=10.0, cf_rl=20.0, ug1_bias=-8.0, half_swing=20.0),
}


def _curves(screen_share: float) -> List[Dict]:
    """A 12AU7 whose current goes to its anode - or the same current, a part of
    it by a screen on the anode."""
    model, _points = quick_triode("12AU7")
    points = []
    for level in range(-30, 1):
        for ua in range(10, 501, 10):
            whole = max(float(model.ia(float(ua), float(level), 0.0)), 0.0)
            anode = whole / (1.0 + screen_share)
            point = {"ua": float(ua), "ug1": float(level), "ia": anode, "series_id": SERIES}
            points.append({**point, "ug2_mode": TOPOLOGY_TRIODE} if not screen_share else {
                **point, "ug2": float(ua), "ig2": whole - anode, "ug2_mode": TOPOLOGY_TRIODE_CONNECTED})
    return points


TRIODE, TIED = _curves(0.0), _curves(SHARE)


def _model(screen_share: float) -> Any:
    """What a fit of those curves gives: a model of the current of the anode."""
    model, _points = quick_triode("12AU7")
    return replace(model, koren=replace(model.koren, kg1=model.koren.kg1 * (1.0 + screen_share)))


def _engine(points: List[Dict], model: Any = None) -> AmplifierEngine:
    engine = AmplifierEngine()
    engine.set_data(points, series_models=None if model is None else {FITTED: model},
                    series_model_parents={FITTED: SERIES})
    return engine


def _of(points: List[Dict], circuit: str, method: str, model: Any = None) -> Any:
    return _engine(points, model).analyze(AmpParams(
        circuit=circuit, hd_method=method, series_id=SERIES,
        sources=[SOURCE_MEASUREMENTS if model is None else MODEL_TYPE_KOREN], **STAGES[circuit]))


def test_what_the_load_carries() -> None:
    assert load_per_anode(TIED) == pytest.approx(1.0 + SHARE)
    assert load_per_anode(TRIODE) == 1.0
    # a screen at a supply of its own is no part of the load
    apart = [{**point, "ug2": 250.0, "ug2_mode": TOPOLOGY_PENTODE} for point in TIED]
    assert load_per_anode(apart) == 1.0


@pytest.mark.parametrize("method", [HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV])
@pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_SE_XFMR, CIRCUIT_CF])
class TestOneTube:

    def test_the_load_is_given_what_the_triode_gives(self, circuit: str, method: str) -> None:
        whole, tied = (_of(points, circuit, method).per_source[SOURCE_MEASUREMENTS]
                       for points in (TRIODE, TIED))
        for name in ("thd", "hd2", "pout_mw", "ua_0", "ua_mean"):
            assert tied.dist[name] == pytest.approx(whole.dist[name], rel=1e-3), name
        for name in ("gain", "zout"):
            assert tied.stage[name] == pytest.approx(whole.stage[name], rel=1e-3), name

    def test_the_anode_is_spoken_of_by_its_own_current(self, circuit: str, method: str) -> None:
        """Its dissipation is held to its own limit, and the marks of the
        stage stand on the curves that were measured."""
        whole, tied = (_of(points, circuit, method).per_source[SOURCE_MEASUREMENTS]
                       for points in (TRIODE, TIED))
        for name in ("ia_0", "ia_mean", "i_max", "pa_signal_mw"):
            assert tied.dist[name] * (1.0 + SHARE) == pytest.approx(whole.dist[name], rel=1e-3), name


@pytest.mark.parametrize("method", [HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV])
def test_a_pair(method: str) -> None:
    whole, tied = (_of(points, CIRCUIT_PP, method).pp_dist for points in (TRIODE, TIED))
    assert tied["pout_mw"] == pytest.approx(whole["pout_mw"], rel=1e-3)
    assert tied["thd"] == pytest.approx(whole["thd"], abs=0.01)
    for name in ("iq_per_tube", "pa_avg_mw"):
        assert tied[name] * (1.0 + SHARE) == pytest.approx(whole[name], rel=1e-3), name


@pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_SE_XFMR, CIRCUIT_CF])
@pytest.mark.parametrize("method", [HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT])
def test_on_a_model_of_the_anode(circuit: str, method: str) -> None:
    """A model fitted to the curves knows the current of the anode alone."""
    whole, tied = (_of(points, circuit, method, _model(share)).per_source[MODEL_TYPE_KOREN]
                   for points, share in ((TRIODE, 0.0), (TIED, SHARE)))
    assert not tied.model_fallback and tied.stage["method"] == "model"
    for name in ("thd", "pout_mw", "ua_0"):
        assert tied.dist[name] == pytest.approx(whole.dist[name], rel=1e-3), name
    for name in ("gain", "zout"):
        assert tied.stage[name] == pytest.approx(whole.stage[name], rel=1e-3), name
    assert tied.dist["ia_0"] * (1.0 + SHARE) == pytest.approx(whole.dist["ia_0"], rel=1e-3)


@pytest.mark.parametrize("method", [HD_METHOD_CHEBYSHEV, HD_METHOD_DFT])
def test_a_pair_on_a_model_of_the_anode(method: str) -> None:
    whole, tied = (_of(points, CIRCUIT_PP, method, _model(share)).pp_dist
                   for points, share in ((TRIODE, 0.0), (TIED, SHARE)))
    assert tied["pout_mw"] == pytest.approx(whole["pout_mw"], rel=1e-3)
    assert tied["thd"] == pytest.approx(whole["thd"], abs=0.01)
    assert tied["iq_per_tube"] * (1.0 + SHARE) == pytest.approx(whole["iq_per_tube"], rel=1e-3)


# ── the file for LTspice ───────────────────────────────────────────────

def _in_the_file(path: Path, name: str) -> float:
    """A parameter of the subcircuit."""
    return float(re.search(rf"[ +]{name}=([-+.\de]+)", path.read_text(encoding="utf-8")).group(1))


@pytest.mark.parametrize("model_type, scale, power", [
    (MODEL_TYPE_KOREN, "KG1", -1), (MODEL_TYPE_DEMPWOLF, "G", 1)])
def test_a_file_fitted_to_the_scan_carries_both_currents(
        tmp_path: Path, model_type: str, scale: str, power: int) -> None:
    """The circuit drawn around it has one wire to its anode."""
    whole, tied = (fit_and_export_spice(
        str(tmp_path / f"{mode}.sub"), "12AU7", points, topology=mode, model_type=model_type)
        for points, mode in ((TRIODE, TOPOLOGY_TRIODE), (TIED, TOPOLOGY_TRIODE_CONNECTED)))
    assert _in_the_file(tmp_path / f"{TOPOLOGY_TRIODE_CONNECTED}.sub", scale) == pytest.approx(
        _in_the_file(tmp_path / f"{TOPOLOGY_TRIODE}.sub", scale), rel=0.01)
    assert (whole.load_per_anode, tied.load_per_anode) == (1.0, pytest.approx(1.0 + SHARE))
    # the figures of the fit stay those of the curves: of the anode
    fitted = {name.upper(): value for name, value in tied.params.items()}[scale]
    of_the_triode = {name.upper(): value for name, value in whole.params.items()}[scale]
    assert fitted * (1.0 + SHARE) ** power == pytest.approx(of_the_triode, rel=0.01)
    assert tied.rms_error < 0.05 and whole.rms_error < 0.05


def test_a_loaded_model_is_written_with_the_screen_of_its_scan(tmp_path: Path) -> None:
    for name, points, share in (("whole", TRIODE, 0.0), ("tied", TIED, SHARE)):
        result = export_spice_from_model(str(tmp_path / f"{name}.sub"), _model(share), tube_type="12AU7",
                                         load_per_anode=load_per_anode(points))
        text = (tmp_path / f"{name}.sub").read_text(encoding="utf-8")
        assert ("pin A carries the current of both, 1.150 times" in text) is bool(share)
        # the user is told, too: beside the curves of the anode the file reads higher
        told = t("msg.Spice_with_the_screen", pct="15")
        assert (told in spice_file_notes(result, "12AU7")) is bool(share)
    assert _in_the_file(tmp_path / "tied.sub", "KG1") == pytest.approx(
        _in_the_file(tmp_path / "whole.sub", "KG1"), rel=1e-6)


def test_the_check_is_told_the_current_of_the_anode() -> None:
    """The engine tells that; the pin of the file carries both."""
    raw = {"variables": ["time", "Ix(x1:A)"], "data": np.array([[0.0, 0.0115], [1.0, 0.0115]])}
    for per_anode, mean in ((1.0, 11.5), (1.0 + SHARE, 10.0)):
        tube = ltspice_verify.TubeModelFile("m.sub", "T", False, per_anode)
        assert ltspice_verify._anode_avg_ma(raw, tube) == pytest.approx(mean)


@pytest.mark.ltspice
@pytest.mark.skipif(not ltspice_verify.ltspice_available(), reason="no LTspice")
@pytest.mark.timeout(120)
@pytest.mark.parametrize("fitted", [False, True], ids=["a fresh fit", "the model of the analysis"])
def test_ltspice_agrees_with_the_analysis(tmp_path: Path, fitted: bool) -> None:
    params = AmpParams(circuit=CIRCUIT_SE_XFMR, hd_method=HD_METHOD_DFT, series_id=SERIES,
                       sources=[MODEL_TYPE_KOREN], **STAGES[CIRCUIT_SE_XFMR])
    engine = _engine(TIED, _model(SHARE))
    dist = engine.analyze(params).per_source[MODEL_TYPE_KOREN].dist
    run = ltspice_verify.run_verification(ltspice_verify.VerifyRequest(
        circuit=CIRCUIT_SE_XFMR, tube_type="12AU7", topology=TOPOLOGY_TRIODE_CONNECTED, points=TIED,
        ub=params.ub, ug1_bias=params.ug1_bias, half_swing=params.half_swing,
        model=engine.model_for_source(MODEL_TYPE_KOREN, params) if fitted else None,
        **ltspice_verify.stage_fields_from_analysis(params)), workdir=str(tmp_path)).stage_run
    assert run.pout_fund_mw == pytest.approx(dist["pout_fund_mw"], rel=0.02)
    assert run.thd_pct == pytest.approx(dist["thd"], rel=0.03)
    assert run.ia_avg_ma == pytest.approx(dist["ia_mean"], rel=0.01)


# ── the window ─────────────────────────────────────────────────────────

def test_the_panel_says_what_else_the_load_carries(qapp: Any) -> None:
    """The currents on it are of the anode: the resistor of a power supply
    computed by them came out a seventh too large."""
    tab = AmplifierTab()
    for circuit in STAGES:
        for points, share in ((TRIODE, 0.0), (TIED, SHARE)):
            text = tab.format_results_html(_engine(points).analyze(AmpParams(
                circuit=circuit, hd_method=HD_METHOD_5POINT, series_id=SERIES,
                sources=[SOURCE_MEASUREMENTS], **STAGES[circuit])))
            assert (t("amp.screen_through_the_load", pct="15") in text) is bool(share), circuit
            assert (t("amp.screen_through_the_load", pct="0") in text) is False


@pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_SE_XFMR, CIRCUIT_CF])
@pytest.mark.parametrize("fitted", [False, True], ids=["on the curves", "on a model"])
def test_the_supply_feeds_the_screen_through_the_load(qapp: Any, circuit: str, fitted: bool) -> None:
    """Counted at the voltage of the anode, a stage on a resistor drew a
    twentieth less than it does."""
    tab, line = AmplifierTab(), []
    for points, share in ((TRIODE, 0.0), (TIED, SHARE)):
        text = tab.format_results_html(_engine(points, _model(share) if fitted else None).analyze(AmpParams(
            circuit=circuit, hd_method=HD_METHOD_CHEBYSHEV, series_id=SERIES,
            sources=[MODEL_TYPE_KOREN if fitted else SOURCE_MEASUREMENTS], **STAGES[circuit])))
        line.append([float(figure) for figure in re.search(
            t("amp.eta_pdc_line", pdc=r"(\d+)", eta=r"([\d.]+)"), text).groups()])
    whole, tied = line
    assert tied == [pytest.approx(whole[0], rel=5e-3), pytest.approx(whole[1], abs=0.11)]


# ── the optimizer ──────────────────────────────────────────────────────

def _offered(points: List[Dict], circuit: str, model: Any = None) -> OptPoint:
    """The best of a small grid over the bias and the load of a stage, searched
    from there."""
    stage = STAGES[circuit]
    asked = OptimizerConstraints(
        circuit=circuit, hd_method=HD_METHOD_CHEBYSHEV, ug1_range=(-10.0, -6.0), ug1_steps=5,
        ra_range=(10.0, 30.0), ra_steps=3, swing_steps=2, target=OPT_TARGET_MAX_POUT,
        ra_dc=stage.get("ra_dc", 0.0), cf_rk=stage.get("cf_rk", 0.0), cf_rl=stage.get("cf_rl", 0.0))
    levels = sorted({point["ug1"] for point in points})
    found = (optimize_measurements(points, stage["ub"], asked) if model is None
             else optimize_model(model, asked, ug1_values=levels))
    refined = refine_optimum(found.best, points, model, asked, ug1_values=levels)
    assert refined is not None
    return refined


@pytest.mark.parametrize("fitted", [False, True], ids=["on the curves", "on a model"])
@pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_SE_XFMR, CIRCUIT_CF])
def test_the_optimizer_offers_the_same_stage(circuit: str, fitted: bool) -> None:
    whole, tied = (_offered(points, circuit, _engine(points, _model(share)).model_for_source(
        MODEL_TYPE_KOREN, AmpParams(series_id=SERIES, sources=[MODEL_TYPE_KOREN])) if fitted else None)
        for points, share in ((TRIODE, 0.0), (TIED, SHARE)))
    for name in ("ug1", "ra", "half_swing", "ua_0"):
        assert getattr(tied, name) == pytest.approx(getattr(whole, name), rel=1e-3), name
    for name in ("thd", "pout_mw"):
        assert getattr(tied, name) == pytest.approx(getattr(whole, name), rel=2e-3), name
    # ... with what its anode dissipates, not the screen beside it
    for name in ("ia_0", "pa_mw"):
        assert getattr(tied, name) * (1.0 + SHARE) == pytest.approx(getattr(whole, name), rel=1e-3), name


def test_the_model_is_the_same_one_every_time() -> None:
    """Whether a result is still of the stage on the panel is told by it."""
    engine, model = _engine(TIED, _model(SHARE)), None
    params = AmpParams(series_id=SERIES, sources=[MODEL_TYPE_KOREN])
    first = engine.model_for_source(MODEL_TYPE_KOREN, params)
    engine.set_data(TIED, series_models={FITTED: first.anode_model}, series_model_parents={FITTED: SERIES})
    assert engine.model_for_source(MODEL_TYPE_KOREN, params) is first
    assert first.load_per_anode == pytest.approx(1.0 + SHARE)
    # ... and a triode has its model as it is
    model = _model(0.0)
    assert _engine(TRIODE, model).model_for_source(MODEL_TYPE_KOREN, params) is model


@pytest.mark.parametrize("fitted", [False, True], ids=["on the curves", "on a model"])
@pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_SE_XFMR, CIRCUIT_CF, CIRCUIT_PP])
def test_the_line_on_the_plot_runs_through_the_marks_on_the_curves(circuit: str, fitted: bool) -> None:
    """The curves of the plot are those of the anode: a line of the load drawn
    at its own current passed a seventh above every mark."""
    engine = _engine(TIED, _model(SHARE) if fitted else None)
    view = engine.compute_working_line(AmpParams(
        circuit=circuit, series_id=SERIES, hd_method=HD_METHOD_CHEBYSHEV,
        sources=[MODEL_TYPE_KOREN if fitted else SOURCE_MEASUREMENTS], **STAGES[circuit]))
    line = sorted(view.polyline)
    ua, ia = [at for at, _ in line], [current for _, current in line]
    marks = [mark for mark in view.intersections if ua[0] <= mark["ua"] <= ua[-1] and mark["ia"] > 0.1]
    assert len(marks) >= 5
    for mark in marks:
        assert mark["ia"] == pytest.approx(float(np.interp(mark["ua"], ua, ia)), rel=0.01), mark
        assert mark["ia"] == pytest.approx(
            _model(SHARE).ia(mark["ua"], grid_cathode_voltage(mark), 0.0), rel=0.02), mark
