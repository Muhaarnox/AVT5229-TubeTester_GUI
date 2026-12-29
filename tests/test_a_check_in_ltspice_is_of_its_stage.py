"""A check in LTspice belongs to the stage it was started for, and is shown and
printed beside that stage alone.

The table of one lamp stood beside the next one ("+244 %"), a report printed
the check of the stage before when the check of this one had failed, a stage
changed while LTspice ran was compared with the run of the old one, a check
stopped half-way gave three quarters of the drive for the stage itself — and a
pair of two tubes was simulated as two copies of the first.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional, Tuple

import pytest
from PySide6.QtCore import QObject, QSignalBlocker, Signal
from PySide6.QtWidgets import QMessageBox

import lm19.ltspice_verify as ltspice_verify
from app.main_window import MainWindow
from app.workers import told_to_the_user
from i18n_setup import t
from lm19.amp_engine import AmplifierEngine, AmpParams
from lm19.amplifier.constants import CIRCUIT_PP, CIRCUIT_SE
from lm19.constants import (
    MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS, TOPOLOGY_PENTODE, TOPOLOGY_TRIODE,
)
from lm19.ltspice_verify import (
    LtspiceVerifyError, VerifyRequest, VerifyResult, VerifyRun, build_verify_netlist,
    run_verification,
)
from tests._fixtures import LawTriode, make_triode_points

# ── module local constants ──
UB, RA, BIAS, SWING = 250.0, 22.0, -6.0, 2.0
A, B = 1, 2


def _points(lamp: str, sid: int, ia: float = 1.0) -> List[Dict]:
    return [dict(p, ia=round(p["ia"] * ia, 4), lamp_type="ECC82", lamp_id=lamp)
            for p in make_triode_points(n_ug1=10, series_id=sid)]


def _show(window: MainWindow, **lamps: float) -> None:
    """Measurements of these lamps shown from Compare, each with its current."""
    numbered = dict(enumerate(lamps, start=1))
    window._on_compare_show_main_plot(
        [p for sid, lamp in numbered.items() for p in _points(lamp, sid, lamps[lamp])],
        {sid: f"file {lamp}" for sid, lamp in numbered.items()}, {}, {}, {})


class _Check(QObject):
    """LTspice at work: it answers when the test tells it to."""

    progress = Signal(str)
    finished_result = Signal(object)
    failed = Signal(str)

    def __init__(self, request: VerifyRequest, *_a: object, **_k: object) -> None:
        super().__init__()
        self.request = request

    def start(self) -> None:
        pass

    def cleanup(self, timeout_ms: int = 0) -> bool:
        return True

    def answers(self, *shares: float, thd: float = 5.0, stopped: bool = False) -> None:
        """Runs made at these shares of the drive of the stage."""
        swing = self.request.half_swing
        self.finished_result.emit(VerifyResult(
            model_type=self.request.model_type, data_label=self.request.data_label,
            warnings=[{"code": ltspice_verify.VERIFY_WARN_CANCELLED}] if stopped else [],
            runs=[_run(share, swing, thd * share) for share in shares or (1.0,)]))


def _run(share: float, swing: float, thd: float) -> VerifyRun:
    run = VerifyRun(half_swing=share * swing, thd_pct=thd, hd_pct={2: thd, 3: 0.1},
                    pout_fund_mw=100.0 * share ** 2, ia_avg_ma=8.0)
    run.share = share
    return run


@pytest.fixture
def checks(window: MainWindow, monkeypatch: pytest.MonkeyPatch,
           tmp_path: Path) -> List[_Check]:
    """A stage of A1 on the panel; the checks started of it from now on."""
    started: List[_Check] = []

    def begin(*args: object, **kwargs: object) -> _Check:
        started.append(_Check(*args, **kwargs))
        return started[-1]

    monkeypatch.setattr("app.workers.AmpVerifyWorker", begin)
    monkeypatch.setattr(ltspice_verify, "ltspice_available", lambda *_a: True)
    window.app_config.ltspice_verify_dir = str(tmp_path)
    window.lamp_combo.setCurrentIndex(window.lamp_combo.findText("ECC82"))
    panel = window.amp_control_panel
    with QSignalBlocker(panel):
        for spin, value in ((panel.ub_spin, UB), (panel.ra_spin, RA), (panel.ug1_spin, BIAS),
                            (panel.swing_spin, SWING)):
            spin.setValue(value)
    _show(window, A1=1.0)
    return started


def _check(window: MainWindow, checks: List[_Check]) -> _Check:
    window.amp_control_panel.verify_btn.click()
    return checks[-1]


def _label(window: MainWindow) -> str:
    return window.amp_control_panel.verify_status_label.text()


@pytest.fixture
def printed(window: MainWindow, monkeypatch: pytest.MonkeyPatch,
            tmp_path: Path) -> Callable[[], Tuple[str, str]]:
    """What a report of the stage has of the check, and why it has none."""
    import app.amp_report_pdf as report
    import app.report_options_dialog as options

    seen: Dict[str, str] = {}

    def ask(_parent: object, available: Dict[str, str], *_a: object, **_k: object) -> object:
        seen["why"] = available["amp_ltspice"]
        return options.ReportOptions(sections={"amp_results", "amp_ltspice"}, language="en")

    monkeypatch.setattr(options, "ask_report_options", ask)
    monkeypatch.setattr("app.main_window.QFileDialog.getSaveFileName",
                        staticmethod(lambda *_a, **_k: (str(tmp_path / "stage.pdf"), "")))
    monkeypatch.setattr("app.main_window.QMessageBox.information",
                        staticmethod(lambda *_a, **_k: None))
    monkeypatch.setattr(report, "generate_amp_pdf_report",
                        lambda _path, **asked: seen.update(html=asked["verify_html"]))

    def report_now() -> Tuple[str, str]:
        window.amplifier.report.export()
        return seen["html"], seen["why"]

    return report_now


def _table_of(html: str) -> bool:
    """The table of a stage: the engine against LTspice."""
    return t("report.Verify_col_delta") in html


def _gone(window: MainWindow, printed: Callable[[], Tuple[str, str]]) -> bool:
    """The check has left the panel, which says so, and the report."""
    html, why = printed()
    return (not _table_of(_label(window)) and t("report.Verify_stale") in _label(window)
            and html == "" and t(why) == t("report.Na_verify_stale"))


@pytest.mark.smoke_ui
class TestItStandsBesideItsStage:

    def test_on_the_panel_and_in_the_report(self, window, checks, printed) -> None:
        _check(window, checks).answers()
        assert _table_of(_label(window))
        assert _table_of(printed()[0])

    def test_drawn_again_and_told_of_other_limits_it_is_the_same_stage(
            self, window, checks, printed) -> None:
        _check(window, checks).answers()
        window.plot_mgr.render_all()
        panel = window.amp_control_panel
        panel.show_hd45_cb.toggle()
        panel.pa_max_spin.setValue(panel.pa_max_spin.value() + 1.0)
        assert _table_of(_label(window)) and _table_of(printed()[0])

    def test_another_lamp_under_the_same_figures(self, window, checks, printed) -> None:
        _check(window, checks).answers()
        _show(window, B2=1.3)
        assert window.amp_control_panel.selected_series_id() == A
        assert _gone(window, printed)

    @pytest.mark.parametrize("change", [
        lambda panel: panel.ra_spin.setValue(RA + 1.0),
        lambda panel: panel.ug1_spin.setValue(BIAS - 0.5),
        lambda panel: panel.hd_method_combo.setCurrentIndex(1),
        lambda panel: panel.circuit_combo.setCurrentIndex(1)],
        ids=["the load", "the bias", "the method", "the circuit"])
    def test_another_stage(self, window, checks, printed, change) -> None:
        _check(window, checks).answers()
        change(window.amp_control_panel)
        assert _gone(window, printed)

    def test_the_stage_put_back_does_not_bring_it_back(self, window, checks, printed) -> None:
        _check(window, checks).answers()
        panel = window.amp_control_panel
        panel.ra_spin.setValue(RA + 1.0)
        panel.ra_spin.setValue(RA)
        assert _gone(window, printed)

    def test_the_plots_cleared(self, window, checks) -> None:
        _check(window, checks).answers()
        window.plot_mgr.clear_all()
        assert not _table_of(_label(window)) and t("report.Verify_stale") in _label(window)
        _show(window, A1=1.0)
        assert not _table_of(_label(window))


@pytest.mark.smoke_ui
class TestTheStageChangedWhileLtspiceRan:

    def test_its_figures_are_of_no_stage_on_the_panel(self, window, checks, printed) -> None:
        """The engine of one stage against LTspice of another: "+137 %"."""
        check = _check(window, checks)
        window.amp_control_panel.ra_spin.setValue(3.0 * RA)
        check.answers()
        assert _gone(window, printed)

    def test_put_back_before_the_end_it_is_the_stage_checked(self, window, checks) -> None:
        engine = window.amplifier.result.per_source[SOURCE_MEASUREMENTS].dist["thd"]
        check = _check(window, checks)
        window.amp_control_panel.ra_spin.setValue(3.0 * RA)
        window.amp_control_panel.ra_spin.setValue(RA)
        check.answers()
        assert f"<td>{engine:.2f}</td><td>5.00</td>" in _label(window)

    def test_a_report_meanwhile_has_none(self, window, checks, printed) -> None:
        check = _check(window, checks)
        html, why = printed()
        assert html == "" and t(why) == t("report.Na_verify_running")
        check.answers()
        assert _table_of(printed()[0])


@pytest.mark.smoke_ui
class TestACheckThatGaveNothing:

    def test_leaves_none_the_one_before_least_of_all(self, window, checks, printed,
                                                    monkeypatch) -> None:
        """The table of the stage before was printed as that of this one."""
        told: List[str] = []
        monkeypatch.setattr(QMessageBox, "critical", staticmethod(
            lambda _parent, _title, text: told.append(text)))
        _check(window, checks).answers()
        window.amp_control_panel.ra_spin.setValue(9.0)
        _check(window, checks).failed.emit("LTspice timed out")
        assert told == [t("report.Verify_failed", error="LTspice timed out")]
        html, why = printed()
        assert html == "" and t(why) == t("report.Na_no_verify")
        assert not _table_of(_label(window))

    def test_stopped_before_the_stage_it_has_no_figures_of_it(self, window, checks,
                                                              printed) -> None:
        """Three of the four drives were run."""
        _check(window, checks).answers(0.25, 0.5, 0.75, stopped=True)
        assert not _table_of(_label(window))
        assert t("report.Verify_unfinished") in _label(window)
        html, why = printed()
        assert html == "" and t(why) == t("report.Na_verify_unfinished")

    def test_stopped_after_it_the_figures_are_those_of_the_stage(self, window, checks,
                                                                 printed) -> None:
        _check(window, checks).answers(0.25, 0.5, 0.75, 1.0, stopped=True)
        assert "<td>5.00</td>" in _label(window) and _table_of(printed()[0])


# ── what the stage is computed on ──

def _computed_on(points: List[Dict], models: Optional[Dict] = None,
                 **stage: object) -> tuple:
    engine = AmplifierEngine()
    engine.set_data(points, series_models=models or {}, series_model_parents={
        sid: A for sid in models or {}})
    return engine.computed_on(AmpParams(**{"series_id": A, **stage}))


class TestWhatAStageIsComputedOn:

    PAIR = dict(circuit=CIRCUIT_PP, pp_matched=False, pp_tube_b_sid=B)

    def test_the_readings_of_its_tube(self) -> None:
        one = _computed_on(_points("A1", A))
        assert _computed_on(_points("A1", A)) == one
        assert _computed_on(_points("A1", A) + _points("B2", B, 1.2)) == one
        assert _computed_on(_points("A1", A, 1.01)) != one
        assert _computed_on(_points("A7", A)) != one             # another lamp

    def test_and_those_of_the_second_of_a_pair_of_two(self) -> None:
        def pair(second: float, **stage: object) -> tuple:
            return _computed_on(_points("A1", A) + _points("B2", B, second), **stage)
        assert pair(1.2, **self.PAIR) != pair(1.3, **self.PAIR)
        # nothing of it is in a matched pair, nor in one tube alone
        assert pair(1.2, **{**self.PAIR, "pp_matched": True}) == pair(1.3)
        assert pair(1.2, **{**self.PAIR, "circuit": CIRCUIT_SE}) == pair(1.3)

    def test_the_model_ticked(self) -> None:
        points, fitted, refitted = _points("A1", A), LawTriode(), LawTriode()
        on_the_model = dict(sources=[MODEL_TYPE_KOREN])
        one = _computed_on(points, {5: fitted}, **on_the_model)
        assert _computed_on(points, {5: fitted}, **on_the_model) == one
        assert _computed_on(points, {5: refitted}, **on_the_model) != one
        # one that is not asked is no part of the stage
        assert _computed_on(points, {5: fitted}) == _computed_on(points, {5: refitted})


# ── both tubes of a pair ──

@pytest.mark.smoke_ui
class TestAPairOfTwoIsSimulatedAsTwo:

    @pytest.fixture
    def pair(self, window: MainWindow, checks: List[_Check]) -> List[_Check]:
        _show(window, A1=1.0, B2=1.3)
        panel = window.amp_control_panel
        panel.circuit_combo.setCurrentIndex(panel.circuit_combo.findData(CIRCUIT_PP))
        panel.pp_matched_check.setChecked(False)
        panel.pp_tube_b_combo.setCurrentIndex(0)
        panel.pp_raa_spin.setValue(20.0)
        assert window.amplifier.result.pp_dist is not None
        return checks

    def test_each_tube_goes_with_what_was_measured_on_it(self, window, pair) -> None:
        request = _check(window, pair).request
        assert {p["lamp_id"] for p in request.points} == {"A1"}
        second = request.tube_b
        assert {p["lamp_id"] for p in second.points} == {"B2"}
        assert (second.tube_type, second.topology, second.model) == (
            "ECC82", TOPOLOGY_TRIODE, None)
        assert request.data_label.endswith("file A1") and second.data_label.endswith("file B2")

    @pytest.mark.parametrize("owner", [A, B])
    def test_each_by_the_model_the_analysis_would_take(self, window, pair, owner) -> None:
        """A model of the one is none of the other: that one is fitted."""
        model = LawTriode()
        window.plot_mgr.series_models[7] = model
        window.plot_mgr.series_model_parents[7] = owner
        window.plot_mgr.points = window.plot_mgr.points + _points("A1", 7)
        window.plot_mgr.render_all()
        window.amplifier.result.params.sources = [MODEL_TYPE_KOREN]
        request = _check(window, pair).request
        assert (request.model, request.tube_b.model) == (
            (model, None) if owner == A else (None, model))

    def test_a_matched_pair_has_no_second(self, window, pair) -> None:
        window.amp_control_panel.pp_matched_check.setChecked(True)
        assert _check(window, pair).request.tube_b is None


def _tube_b(points: List[Dict], **more: object) -> object:
    return ltspice_verify.VerifyTube(tube_type="ECC82", topology=TOPOLOGY_TRIODE,
                                     points=points, data_label="B2 · file B2", **more)


class TestTheNetlistOfAPairOfTwo:

    def _netlist(self, **more: object) -> str:
        """... whose first tube is a triode."""
        return build_verify_netlist(CIRCUIT_PP, sub_path="a.sub", sub_name="ECC82", pentode=False,
                                    ub=UB, ra_ohm=20e3, bias_v=BIAS, amp_v=SWING, **more)

    def _calls(self, netlist: str) -> Dict[str, List[str]]:
        return {line.split()[0]: line.split()[1:] for line in netlist.splitlines()
                if line.startswith("X")}

    def test_it_holds_both_models(self) -> None:
        netlist = self._netlist(tube_b=ltspice_verify.TubeModelFile("b.sub", "ECC82_B", False))
        calls = self._calls(netlist)
        assert calls["XA"][-1] == "ECC82" and calls["XB"][-1] == "ECC82_B"
        assert netlist.count(".include") == 2 and '"b.sub"' in netlist

    def test_one_tube_twice_has_one(self) -> None:
        netlist = self._netlist()
        assert {call[-1] for call in self._calls(netlist).values()} == {"ECC82"}
        assert netlist.count(".include") == 1

    def test_each_is_called_with_the_pins_it_has(self) -> None:
        """A triode beside a pentode: one screen, and its supply."""
        netlist = self._netlist(
            ug2_v=250.0, tube_b=ltspice_verify.TubeModelFile("b.sub", "EL84_B", True))
        calls = self._calls(netlist)
        assert len(calls["XA"]) == 4 and len(calls["XB"]) == 5
        assert "Vg2b" in netlist and "Vg2a" not in netlist

    def test_no_other_circuit_has_a_second(self) -> None:
        with pytest.raises(LtspiceVerifyError, match="second tube"):
            build_verify_netlist(CIRCUIT_SE, sub_path="a.sub", sub_name="ECC82", pentode=False,
                                 ub=UB, ra_ohm=5e3, bias_v=BIAS, amp_v=SWING,
                                 tube_b=ltspice_verify.TubeModelFile("b.sub", "X", False))


class TestTheRunOfAPairOfTwo:
    """The simulation itself, up to the program that is started for it."""

    FOUR = {"fund_v": 100.0, "thd_pct": 3.0, "hd_pct": {2: 2.5, 3: 1.0}}

    @pytest.fixture
    def simulated(self, monkeypatch: pytest.MonkeyPatch,
                  tmp_path: Path) -> Callable[..., Tuple[VerifyResult, Path]]:
        monkeypatch.setattr(ltspice_verify, "ltspice_available", lambda *_a: True)
        monkeypatch.setattr(ltspice_verify, "_run_ltspice_batch", lambda *_a, **_k: None)
        monkeypatch.setattr(ltspice_verify, "read_ltspice_log", lambda _path: "")
        monkeypatch.setattr(ltspice_verify, "parse_four_table", lambda _log: dict(self.FOUR))
        monkeypatch.setattr(ltspice_verify, "parse_raw", lambda _path: {
            "variables": ["time", "Ix(xa:A)", "Ix(xb:A)"],
            "data": ltspice_verify.np.array([[0.0, 0.008, 0.011], [1.0, 0.008, 0.011]])})

        def run(**asked: object) -> Tuple[VerifyResult, Path]:
            request = VerifyRequest(**{**dict(
                circuit=CIRCUIT_PP, tube_type="ECC82", topology=TOPOLOGY_TRIODE,
                points=_points("A1", A), ub=UB, ra_kohm=20.0, ug1_bias=BIAS, half_swing=SWING,
                data_label="A1 · file A1"), **asked})
            return run_verification(request, workdir=str(tmp_path)), tmp_path

        return run

    def test_each_model_is_fitted_to_its_own_tube(self, simulated) -> None:
        result, folder = simulated(tube_b=_tube_b(_points("B2", B, 1.3)))
        first, second = ((folder / name).read_text(encoding="utf-8") for name in (
            "verify_model.sub", "verify_model_b.sub"))
        assert ".SUBCKT ECC82 " in first and ".SUBCKT ECC82_B " in second
        assert first.split(".SUBCKT")[1].split("\n", 1)[1] != (
            second.split(".SUBCKT")[1].split("\n", 1)[1])
        netlist = (folder / "verify_run0.cir").read_text(encoding="ascii")
        assert "ECC82_B" in netlist and "verify_model_b.sub" in netlist
        # ... and the result has both, with the mean current of each
        assert [(tube.model_type, tube.data_label) for tube in result.tubes] == [
            (MODEL_TYPE_KOREN, "A1 · file A1"), (MODEL_TYPE_KOREN, "B2 · file B2")]
        assert all(tube.fit_rms_ma is not None for tube in result.tubes)
        assert (result.runs[0].ia_avg_ma, result.runs[0].ia_avg_b_ma) == pytest.approx((8.0, 11.0))

    def test_without_a_model_of_the_second_nothing_is_simulated(self, simulated) -> None:
        """Two readings: no fit. The user is told of which tube, and why."""
        with pytest.raises(LtspiceVerifyError) as raised:
            simulated(tube_b=_tube_b(_points("B2", B)[:2]))
        said = told_to_the_user(raised.value)
        assert "B2 · file B2" in said and "ECC82" not in said
        assert said == t("report.Verify_no_model_b", tube="B2 · file B2",
                         error=told_to_the_user(raised.value.failure))

    def test_a_model_no_file_can_be_made_of_is_refused_as_one(self, simulated) -> None:
        with pytest.raises(LtspiceVerifyError) as raised:
            simulated(tube_b=_tube_b(_points("B2", B), model=SimpleNamespace(
                topology=TOPOLOGY_PENTODE, name="of no kind")))
        assert raised.value.tube == "B2 · file B2"

    def test_the_runs_of_a_sweep_know_their_drives(self, simulated) -> None:
        result, _folder = simulated(amp_sweep=True)
        assert [run.half_swing / SWING for run in result.runs] == pytest.approx(
            [run.share for run in result.runs])
        assert result.stage_run is result.runs[-1] and result.stage_run.half_swing == SWING

    def test_a_sweep_stopped_before_its_end_has_no_stage(self, simulated, monkeypatch) -> None:
        done: List[int] = []

        def runs_three(*_a: object, **_k: object) -> None:
            done.append(1)
            if len(done) > 3:
                raise ltspice_verify._Cancelled()

        monkeypatch.setattr(ltspice_verify, "_run_ltspice_batch", runs_three)
        result, _folder = simulated(amp_sweep=True)
        assert len(result.runs) == 3 and result.stage_run is None
        assert result.warnings == [{"code": ltspice_verify.VERIFY_WARN_CANCELLED}]
