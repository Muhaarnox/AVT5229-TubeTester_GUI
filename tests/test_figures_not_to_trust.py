"""Figures that are not those of a working stage are shown as such.

One rule (``figures_not_to_trust``) for everything that shows or picks
figures: the optimizer does not offer such a point, a sweep leaves it
out of its rows and tells how many it left out, the panel says so above
its figures. The panel used to show a pair biased among the pieces of a
drifting curve with THD of hundreds of percent and amperes of rest
current as plain results, and a sweep drew such points as a curve.
"""

from __future__ import annotations

import inspect
import json
import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import pytest

import lm19.amp_engine as amp_engine
import lm19.amp_figures as amp_figures
import lm19.amplifier.distortion as distortion
import lm19.amplifier.sweeps as sweeps
import lm19.optimizer_point as optimizer_point
from app.amplifier_report import (
    format_source_results,
    format_warnings_html,
    untrusted_reason_text,
    warning_text,
)
from app.ui_theme import AMP_WARNING_HTML_COLOR, COLOR_LEVEL_BAD_TEXT
from app.stage_text import left_out_reason
from i18n_setup import t
from lm19.amp_engine import (
    ENGINE_WARNING_CODES,
    WARN_DFT_NEWTON_NOT_CONVERGED,
    WARN_FIGURES_NOT_TO_TRUST,
    WARN_SWEEP_POINTS_LEFT_OUT,
    WARN_SWEEP_SWING_HELD,
    AmplifierEngine,
    AmpParams,
    SourceResult,
)
from lm19.amplifier import (
    PushPullLoadLine,
    ResistiveLoadLine,
    figures_not_to_trust,
)
from lm19.amplifier.constants import (
    BEYOND_SCAN_SHARE_MAX,
    KEY_GUESSED_SHARE,
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    LEFT_OUT_REASONS,
    SWEEP_FEW_LEVELS,
    SWEEP_SWING_HELD,
    THD_NOT_A_STAGE_PCT,
    UNTRUSTED_BEYOND_SCAN,
    UNTRUSTED_NOT_A_STAGE,
    UNTRUSTED_NOT_SOLVED,
    UNTRUSTED_REASONS,
)
from lm19.constants import SOURCE_MEASUREMENTS

pytestmark = [pytest.mark.smoke_analysis]

# ── module local constants ──
FIXTURES = Path(__file__).resolve().parent / "spice_test_data" / "converted"
TUBE = "EL84"
UB = 300.0
UG2_SCAN = 250.0
NO_PA_LIMIT_W = 1000.0
SCREEN_RESISTOR_KOHM = 22.0
SCREEN_SUPPLY_V = 290.0
# the name every module holds the rule under (it reads like the warning
# code of the engine, which is another thing)
RULE = figures_not_to_trust.__name__


def _engine(el84: Tuple[object, List[Dict]],
            with_model: bool = True) -> AmplifierEngine:
    model, points = el84
    engine = AmplifierEngine()
    engine.set_data(points, series_labels={}, srk=None, is_triode=False,
                    series_models={0: model} if with_model else None)
    return engine


def _params(circuit: str, **overrides: object) -> AmpParams:
    fields: Dict[str, object] = dict(
        circuit=circuit, ub=UB, ug1_bias=-8.0, half_swing=4.0, ra=5.2,
        pp_raa=8.0, ug2_filter=UG2_SCAN, hd_method=HD_METHOD_DFT,
        series_id=0, sources=[SOURCE_MEASUREMENTS], pa_max=NO_PA_LIMIT_W,
        amp_steps=6, ra_steps=3, ra_min_factor=0.9, ra_max_factor=1.1)
    fields.update(overrides)
    return AmpParams(**fields)


def _warnings(result: object) -> List[Dict]:
    return result.per_source[SOURCE_MEASUREMENTS].warnings


def _said(result: object, code: str) -> List[Dict]:
    return [w for w in _warnings(result) if w["code"] == code]


# ── one rule ──────────────────────────────────────────────────────────

class TestOneRule:

    @pytest.mark.parametrize("module", [optimizer_point, amp_engine, amp_figures, sweeps])
    def test_everything_asks_the_same_function(self, module: object) -> None:
        assert module.figures_not_to_trust is distortion.figures_not_to_trust
        assert figures_not_to_trust is distortion.figures_not_to_trust

    def test_the_reasons_are_the_registry(self) -> None:
        answers = {
            figures_not_to_trust({"thd": 1.0, "n_not_converged": 1}),
            figures_not_to_trust({"thd": THD_NOT_A_STAGE_PCT + 1.0}),
            figures_not_to_trust({
                "thd": 1.0,
                KEY_GUESSED_SHARE: BEYOND_SCAN_SHARE_MAX + 0.1}),
        }
        assert answers == UNTRUSTED_REASONS
        assert figures_not_to_trust({"thd": 1.0}) == ""

# ── the panel ─────────────────────────────────────────────────────────

class TestThePanelSaysIt:

    @pytest.mark.parametrize("circuit", [
        CIRCUIT_SE, CIRCUIT_SE_XFMR, CIRCUIT_CF, CIRCUIT_PP])
    @pytest.mark.parametrize("reason", sorted(UNTRUSTED_REASONS))
    def test_of_the_figures_of_every_circuit(
            self, el84: Tuple[object, List[Dict]],
            monkeypatch: pytest.MonkeyPatch,
            circuit: str, reason: str) -> None:
        asked: List[Dict] = []

        def rule(dist: Dict) -> str:
            asked.append(dist)
            return reason

        monkeypatch.setattr(amp_figures, RULE, rule)
        result = _engine(el84).analyze(_params(circuit))
        figures = (result.pp_dist if circuit == CIRCUIT_PP
                   else result.per_source[SOURCE_MEASUREMENTS].dist)
        assert figures is not None
        assert any(dist is figures for dist in asked)
        assert _said(result, WARN_FIGURES_NOT_TO_TRUST) == [
            {"code": WARN_FIGURES_NOT_TO_TRUST, "reason": reason}]

    @pytest.mark.parametrize("circuit", [
        CIRCUIT_SE, CIRCUIT_SE_XFMR, CIRCUIT_CF, CIRCUIT_PP])
    @pytest.mark.parametrize("with_model", [True, False])
    def test_a_working_stage_is_not_called_names(
            self, el84: Tuple[object, List[Dict]],
            circuit: str, with_model: bool) -> None:
        method = HD_METHOD_DFT if with_model else HD_METHOD_5POINT
        result = _engine(el84, with_model).analyze(
            _params(circuit, hd_method=method))
        assert not _said(result, WARN_FIGURES_NOT_TO_TRUST)
        assert not _said(result, WARN_SWEEP_POINTS_LEFT_OUT)

    def test_a_stage_with_no_figures_has_nothing_to_distrust(
            self, el84: Tuple[object, List[Dict]],
            monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(amp_figures, RULE,
                            lambda dist: UNTRUSTED_NOT_SOLVED)
        # a bias above every measured level: no figures at all
        result = _engine(el84, with_model=False).analyze(_params(
            CIRCUIT_SE, ug1_bias=5.0, hd_method=HD_METHOD_5POINT))
        assert result.per_source[SOURCE_MEASUREMENTS].dist is None
        assert not _said(result, WARN_FIGURES_NOT_TO_TRUST)


class TestThePairAmongThePiecesOfADriftingCurve:
    """The scan of a 300B whose "0 V" curve was recorded with the grid
    drifting from -4.9 V to -0.1 V: a dozen levels of one to seven
    readings. A pair biased among them is computed from pieces."""

    @pytest.fixture(scope="class")
    def engine(self) -> AmplifierEngine:
        points = json.loads((FIXTURES / "triode_300B_curvetracedata.json")
                            .read_text(encoding="utf-8"))["points"]
        engine = AmplifierEngine()
        engine.set_data(points, is_triode=True)
        return engine

    def _pair(self, engine: AmplifierEngine, bias: float = -3.25, half_swing: float = 2.0,
              **fields: object) -> object:
        return engine.analyze(AmpParams(
            ub=242.86, ug1_bias=bias, half_swing=half_swing,
            circuit=CIRCUIT_PP, pp_raa=3.105, pa_max=40.0, **fields))

    def test_harmonics_above_the_fundamental(
            self, engine: AmplifierEngine) -> None:
        result = self._pair(engine, hd_method=HD_METHOD_CHEBYSHEV)
        assert result.pp_dist["thd"] > THD_NOT_A_STAGE_PCT
        assert _said(result, WARN_FIGURES_NOT_TO_TRUST) == [
            {"code": WARN_FIGURES_NOT_TO_TRUST,
             "reason": UNTRUSTED_NOT_A_STAGE}]

    def test_most_of_the_signal_read_beyond_the_scan(
            self, engine: AmplifierEngine) -> None:
        result = self._pair(engine, -5.263, 4.643, hd_method=HD_METHOD_CHEBYSHEV)
        dist = result.pp_dist
        assert dist["thd"] < THD_NOT_A_STAGE_PCT
        assert dist[KEY_GUESSED_SHARE] > BEYOND_SCAN_SHARE_MAX
        assert _said(result, WARN_FIGURES_NOT_TO_TRUST) == [
            {"code": WARN_FIGURES_NOT_TO_TRUST,
             "reason": UNTRUSTED_BEYOND_SCAN}]

    def test_the_panel_puts_it_above_the_figures(
            self, engine: AmplifierEngine) -> None:
        result = self._pair(engine, hd_method=HD_METHOD_CHEBYSHEV)
        lines = format_warnings_html(_warnings(result))
        assert COLOR_LEVEL_BAD_TEXT in lines[0]
        assert t("amp.warn_figures_not_to_trust", reason=t(
            "amp.untrusted_not_a_stage",
            limit=f"{THD_NOT_A_STAGE_PCT:.0f}")) in lines[0]


# ── the texts ─────────────────────────────────────────────────────────

class TestTheWords:

    def _warning(self, reason: str) -> Dict:
        return {"code": WARN_FIGURES_NOT_TO_TRUST, "reason": reason}

    def test_the_headline_stands_first_in_the_colour_of_a_failure(
            self) -> None:
        other = {"code": WARN_DFT_NEWTON_NOT_CONVERGED, "n": 3,
                 "n_samples": 64}
        lines = format_warnings_html(
            [other, self._warning(UNTRUSTED_NOT_SOLVED)])
        assert len(lines) == 2
        assert COLOR_LEVEL_BAD_TEXT in lines[0] and "<b>" in lines[0]
        assert warning_text(self._warning(UNTRUSTED_NOT_SOLVED)) in lines[0]
        assert AMP_WARNING_HTML_COLOR in lines[1]
        assert COLOR_LEVEL_BAD_TEXT not in lines[1]
        assert "<b>" not in lines[1]
        assert warning_text(other) in lines[1]

    def test_other_warnings_keep_their_order(self) -> None:
        codes = sorted(ENGINE_WARNING_CODES - {WARN_FIGURES_NOT_TO_TRUST})
        lines = format_warnings_html([{"code": code} for code in codes])
        assert lines == [
            f'<span style="color:{AMP_WARNING_HTML_COLOR}">⚠ '
            f"{warning_text({'code': code})}</span>" for code in codes]

    def test_the_source_block_begins_with_it(self) -> None:
        source = SourceResult(warnings=[
            {"code": WARN_DFT_NEWTON_NOT_CONVERGED, "n": 3, "n_samples": 64},
            self._warning(UNTRUSTED_NOT_SOLVED)])
        html = format_source_results(source, 12.0)
        assert html.index(t("amp.untrusted_not_solved")) < html.index(
            warning_text(source.warnings[0]))

    @pytest.mark.parametrize("reason", sorted(UNTRUSTED_REASONS))
    def test_every_reason_is_said_in_words(self, reason: str) -> None:
        text = untrusted_reason_text(reason)
        assert text != reason and "%{" not in text
        assert text in warning_text(self._warning(reason))

    def test_the_limits_in_the_words_are_those_of_the_rule(self) -> None:
        assert f"{THD_NOT_A_STAGE_PCT:.0f}" in untrusted_reason_text(
            UNTRUSTED_NOT_A_STAGE)
        assert f"{100.0 * BEYOND_SCAN_SHARE_MAX:.0f}" in (
            untrusted_reason_text(UNTRUSTED_BEYOND_SCAN))

    def test_a_reason_without_words_stays_visible(self) -> None:
        assert untrusted_reason_text("a_new_reason") == "a_new_reason"
        assert "a_new_reason" in warning_text(self._warning("a_new_reason"))
        # a warning that lost its reason is still a warning
        assert warning_text({"code": WARN_FIGURES_NOT_TO_TRUST})

# ── the sweeps ────────────────────────────────────────────────────────

def _data(el84: Tuple[object, List[Dict]]) -> List[Dict]:
    return el84[1]


Sweep = Callable[[Tuple[object, List[Dict]], Optional[List[str]]], List[Dict]]

# every sweep of the module, by the name of the function that walks it
SWEEPS: Dict[str, Sweep] = {
    "sweep_amplitude": lambda el84, out: sweeps.sweep_amplitude(
        _data(el84), ResistiveLoadLine(UB, 3.0), -8.0,
        ug2_filter=UG2_SCAN, steps=6, left_out=out),
    "sweep_ra": lambda el84, out: sweeps.sweep_ra(
        _data(el84), UB, ra_min=2.0, ra_max=4.0, ug1_bias=-8.0,
        half_swing=4.0, ug2_filter=UG2_SCAN, steps=5, left_out=out),
    "sweep_ra_pp": lambda el84, out: sweeps.sweep_ra_pp(
        _data(el84), UB, 6.0, 10.0, -9.0, half_swing=4.0,
        ug2_filter=UG2_SCAN, steps=5, left_out=out),
    "sweep_pp_amplitude_model": lambda el84, out:
        sweeps.sweep_pp_amplitude_model(
            el84[0], PushPullLoadLine(UB, ra_aa=8.0), -9.0, ug2=UG2_SCAN,
            max_swing=6.0, steps=5, left_out=out),
    "sweep_pp_amplitude": lambda el84, out: sweeps.sweep_pp_amplitude(
        _data(el84), PushPullLoadLine(UB, ra_aa=8.0), -9.0,
        ug2_filter=UG2_SCAN, steps=6, left_out=out),
}


def _sweep_functions() -> List[str]:
    return sorted(
        name for name, member in inspect.getmembers(
            sweeps, inspect.isfunction)
        if member.__module__ == sweeps.__name__
        and name.lstrip("_").startswith("sweep_"))


class TestSweepsLeaveSuchPointsOut:

    def test_every_sweep_of_the_module_is_here(self) -> None:
        assert _sweep_functions() == sorted(SWEEPS)

    @pytest.mark.parametrize("name", _sweep_functions())
    def test_every_sweep_takes_the_list_of_reasons(self, name: str) -> None:
        signature = inspect.signature(getattr(sweeps, name))
        assert "left_out" in signature.parameters, name

    @pytest.mark.parametrize("name", sorted(SWEEPS))
    def test_a_working_stage_loses_no_point(
            self, el84: Tuple[object, List[Dict]], name: str) -> None:
        """No point of a working stage is left out for its figures; a
        point whose swing the curves do not hold (a fixed swing near the
        edge of the levels) is no point of the sweep either."""
        left_out: List[str] = []
        rows = SWEEPS[name](el84, left_out)
        assert len(rows) >= 3, name
        assert set(left_out) <= {SWEEP_SWING_HELD}

    @staticmethod
    def _computed(el84: Tuple[object, List[Dict]], name: str
                  ) -> Tuple[List[Dict], List[str], int]:
        """The rows of the sweep, the reasons of the points it left out,
        and how many points it computed figures for."""
        reasons: List[str] = []
        rows = SWEEPS[name](el84, reasons)
        return rows, reasons, len(rows) + len(reasons)

    @pytest.mark.parametrize("name", sorted(SWEEPS))
    def test_points_not_to_trust_are_no_rows(
            self, el84: Tuple[object, List[Dict]],
            monkeypatch: pytest.MonkeyPatch, name: str) -> None:
        _whole, _held, computed = self._computed(el84, name)
        monkeypatch.setattr(sweeps, RULE,
                            lambda dist: UNTRUSTED_NOT_SOLVED)
        left_out: List[str] = []
        assert SWEEPS[name](el84, left_out) == []
        # figures not to trust are told before a held swing
        assert left_out == [UNTRUSTED_NOT_SOLVED] * computed

    @pytest.mark.parametrize("name", sorted(SWEEPS))
    def test_the_rest_of_the_sweep_stays(
            self, el84: Tuple[object, List[Dict]],
            monkeypatch: pytest.MonkeyPatch, name: str) -> None:
        whole, held, _computed = self._computed(el84, name)
        worst = max(row["thd"] for row in whole)
        assert sum(row["thd"] == worst for row in whole) == 1

        def rule(dist: Dict) -> str:
            return UNTRUSTED_NOT_A_STAGE if dist["thd"] == worst else ""

        monkeypatch.setattr(sweeps, RULE, rule)
        left_out: List[str] = []
        rows = SWEEPS[name](el84, left_out)
        assert rows == [row for row in whole if row["thd"] != worst]
        assert sorted(left_out) == sorted([UNTRUSTED_NOT_A_STAGE] + held)

    @pytest.mark.parametrize("name", sorted(SWEEPS))
    def test_the_log_has_it_once_a_sweep(
            self, el84: Tuple[object, List[Dict]],
            monkeypatch: pytest.MonkeyPatch,
            caplog: pytest.LogCaptureFixture, name: str) -> None:
        _whole, _held, computed = self._computed(el84, name)
        monkeypatch.setattr(sweeps, RULE,
                            lambda dist: UNTRUSTED_BEYOND_SCAN)
        with caplog.at_level(logging.WARNING, logger=sweeps.__name__):
            caplog.clear()
            # without a list of the caller: the log is all there is
            SWEEPS[name](el84, None)
        said = [record for record in caplog.records
                if "left out" in record.getMessage()]
        assert len(said) == 1, name
        message = said[0].getMessage()
        assert str(computed) in message
        assert UNTRUSTED_BEYOND_SCAN in message

    @pytest.mark.parametrize("name", sorted(SWEEPS))
    def test_a_swing_the_curves_do_not_hold_is_no_row(
            self, el84: Tuple[object, List[Dict]],
            monkeypatch: pytest.MonkeyPatch, name: str) -> None:
        """A point whose method read a smaller swing than the point asks
        for (the curves end before it) is another stage: no row, and the
        reason handed to the caller is the held swing."""
        whole, held, computed = self._computed(el84, name)
        real = sweeps.figures_not_to_trust
        seen: List[int] = []

        def every_other_held(dist: Dict) -> str:
            # the rule is asked once a computed point: mark every
            # other one as computed at a held swing
            seen.append(1)
            if len(seen) % 2 == 0:
                dist["manual_swing_clamped"] = True
            return real(dist)

        monkeypatch.setattr(sweeps, RULE, every_other_held)
        left_out: List[str] = []
        rows = SWEEPS[name](el84, left_out)
        assert len(seen) == computed
        assert set(left_out) == {SWEEP_SWING_HELD}
        # every other point at least, and those held on their own
        assert len(left_out) >= max(computed // 2, len(held))
        assert len(rows) + len(left_out) == computed
        assert all(row in whole for row in rows)
        assert len(rows) < len(whole)

    def test_the_reasons_of_a_sweep_are_one_registry(self) -> None:
        of_a_sweep = {SWEEP_SWING_HELD, SWEEP_FEW_LEVELS}
        assert LEFT_OUT_REASONS == UNTRUSTED_REASONS | of_a_sweep
        assert not of_a_sweep & UNTRUSTED_REASONS

    def test_each_has_words_of_its_own(self) -> None:
        said = {reason: left_out_reason(reason, t) for reason in LEFT_OUT_REASONS}
        assert len(set(said.values())) == len(LEFT_OUT_REASONS), said

    def test_the_real_rule_is_what_the_sweeps_ask(
            self, el84: Tuple[object, List[Dict]],
            monkeypatch: pytest.MonkeyPatch) -> None:
        """A sweep row built from figures the rule rejects on their own
        merits (not through a patched rule)."""
        real = sweeps.single_ended_figures

        def absurd(*args: object, **kwargs: object) -> Optional[Dict]:
            dist = real(*args, **kwargs)
            if dist is not None:
                dist["thd"] = THD_NOT_A_STAGE_PCT + 50.0
            return dist

        monkeypatch.setattr(sweeps, "single_ended_figures", absurd)
        left_out: List[str] = []
        assert SWEEPS["sweep_amplitude"](el84, left_out) == []
        assert left_out and set(left_out) == {UNTRUSTED_NOT_A_STAGE}


# ── the engine tells what its sweeps left out ─────────────────────────

class TestTheEngineTellsWhatItsSweepsLeftOut:

    def _spied(self, monkeypatch: pytest.MonkeyPatch,
               name: str, calls: List[str]) -> None:
        real = getattr(amp_engine, name)

        def sweep(*args: object, **kwargs: object) -> List[Dict]:
            reasons = kwargs.get("left_out")
            assert isinstance(reasons, list), name
            reasons.append(UNTRUSTED_NOT_SOLVED)
            calls.append(name)
            return real(*args, **kwargs)

        monkeypatch.setattr(amp_engine, name, sweep)

    def _run(self, el84: Tuple[object, List[Dict]],
             monkeypatch: pytest.MonkeyPatch,
             params: AmpParams, with_model: bool = True) -> Tuple[
                 List[str], object]:
        calls: List[str] = []
        for name in ("sweep_amplitude", "sweep_ra",
                     "sweep_pp_amplitude_model", "sweep_pp_amplitude"):
            self._spied(monkeypatch, name, calls)
        return calls, _engine(el84, with_model).analyze(params)

    def _held_screen(self, circuit: str) -> AmpParams:
        return _params(
            circuit, screen_resistor=SCREEN_RESISTOR_KOHM,
            screen_supply=SCREEN_SUPPLY_V, screen_bypass=True)

    def test_single_ended(self, el84: Tuple[object, List[Dict]],
                          monkeypatch: pytest.MonkeyPatch) -> None:
        calls, result = self._run(
            el84, monkeypatch, self._held_screen(CIRCUIT_SE))
        # the swing sweep, its settled twin, the load sweep
        assert calls == ["sweep_amplitude", "sweep_amplitude", "sweep_ra"]
        assert _said(result, WARN_SWEEP_POINTS_LEFT_OUT) == [
            {"code": WARN_SWEEP_POINTS_LEFT_OUT, "n": len(calls)}]

    def test_a_pair_on_its_model(self, el84: Tuple[object, List[Dict]],
                                 monkeypatch: pytest.MonkeyPatch) -> None:
        calls, result = self._run(
            el84, monkeypatch, self._held_screen(CIRCUIT_PP))
        assert calls == ["sweep_pp_amplitude_model"] * 2
        assert _said(result, WARN_SWEEP_POINTS_LEFT_OUT) == [
            {"code": WARN_SWEEP_POINTS_LEFT_OUT, "n": len(calls)}]

    def test_a_pair_on_its_curves(self, el84: Tuple[object, List[Dict]],
                                  monkeypatch: pytest.MonkeyPatch) -> None:
        calls, result = self._run(
            el84, monkeypatch,
            _params(CIRCUIT_PP, hd_method=HD_METHOD_5POINT),
            with_model=False)
        assert calls == ["sweep_pp_amplitude"]
        assert _said(result, WARN_SWEEP_POINTS_LEFT_OUT) == [
            {"code": WARN_SWEEP_POINTS_LEFT_OUT, "n": 1}]

    def test_a_held_swing_is_told_apart(
            self, el84: Tuple[object, List[Dict]],
            monkeypatch: pytest.MonkeyPatch) -> None:
        """Points left out for a swing the curves do not hold are no
        figures not to be trusted: each kind has its own count and its
        own words."""
        real = amp_engine.sweep_ra

        def sweep(*args: object, **kwargs: object) -> List[Dict]:
            kwargs["left_out"].extend(
                [SWEEP_SWING_HELD, UNTRUSTED_NOT_SOLVED, SWEEP_SWING_HELD,
                 SWEEP_SWING_HELD])
            return real(*args, **kwargs)

        monkeypatch.setattr(amp_engine, "sweep_ra", sweep)
        result = _engine(el84, with_model=False).analyze(
            _params(CIRCUIT_SE, hd_method=HD_METHOD_5POINT))
        assert _said(result, WARN_SWEEP_POINTS_LEFT_OUT) == [
            {"code": WARN_SWEEP_POINTS_LEFT_OUT, "n": 1}]
        assert _said(result, WARN_SWEEP_SWING_HELD) == [
            {"code": WARN_SWEEP_SWING_HELD, "n": 3}]
        said = warning_text({"code": WARN_SWEEP_SWING_HELD, "n": 3})
        assert said == t("amp.warn_sweep_swing_held", n=3)
        assert said != f"amp.warn_{WARN_SWEEP_SWING_HELD}"

    def test_the_count_is_that_of_the_points(
            self, el84: Tuple[object, List[Dict]],
            monkeypatch: pytest.MonkeyPatch) -> None:
        params = _params(CIRCUIT_SE, hd_method=HD_METHOD_5POINT)
        whole = _engine(el84, with_model=False).analyze(params)
        rows = whole.per_source[SOURCE_MEASUREMENTS]
        drawn = len(rows.sweep_amp) + len(rows.sweep_ra)
        assert drawn > 0
        monkeypatch.setattr(sweeps, RULE,
                            lambda dist: UNTRUSTED_NOT_SOLVED)
        result = _engine(el84, with_model=False).analyze(params)
        source = result.per_source[SOURCE_MEASUREMENTS]
        assert source.sweep_amp == [] and source.sweep_ra == []
        assert _said(result, WARN_SWEEP_POINTS_LEFT_OUT) == [
            {"code": WARN_SWEEP_POINTS_LEFT_OUT, "n": drawn}]
