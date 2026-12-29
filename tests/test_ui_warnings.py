"""Failure-visibility rule: every failure must reach the user via the UI —
log alone is not a user-facing channel.

Pins the full warning pipeline built for it:
- ``SourceResult.warnings`` population in the amp engine,
- the ⚠ block in the results-panel HTML (``format_warnings_html``),
- ``collect_warnings`` (status-bar feed, multi-source prefixes),
- optimizer refine ``warnings_out`` (nm_not_converged / refine_failed),
- the sign of the top bar (``WarningSign`` / startup cap),
- ``HealthProtectionPayload.ug1_restore_failed`` → dialog line,
- fitter warnings → ``ModelFitResult.warnings``.
"""

from __future__ import annotations


from types import SimpleNamespace

import numpy as np
import pytest



import i18n_setup
from lm19.amplifier.constants import HD_METHOD_DFT
from lm19.amp_engine import (
    WARN_DFT_NO_MODEL,
    WARN_MODEL_FALLBACK,
    WARN_PA_AVG_NOT_CONVERGED,
)
from lm19.amp_engine import (
    WARN_UG2_FILTER_OTHER_LEVEL,
)
from lm19.constants import (
    TOPOLOGY_PENTODE,
    MODEL_TYPE_KOREN,
)
from lm19.tube_model_base import (
    MODEL_WARN_REEFMAN_FEW_UG2,
    MODEL_WARN_DEMPWOLF_BELOW_KNEE,
)
from lm19.optimizer import OPT_WARN_NM_NOT_CONVERGED, OPT_WARN_REFINE_FAILED


# ── Engine: SourceResult.warnings population ─────────────────────────

class TestEngineSourceWarnings:

    @pytest.fixture(scope="class")
    def engine_and_points(self):
        from lm19.amp_engine import AmplifierEngine
        from lm19.tube_sim import quick_pentode
        _, pts = quick_pentode("EL84")
        eng = AmplifierEngine()
        eng.set_data(pts, is_triode=False)
        return eng, pts

    def _params(self, **kw):
        from lm19.amp_engine import AmpParams
        base = dict(ub=300.0, ra=7.0, ug1_bias=-7.0, pa_max=12.0,
                    ug2_filter=250.0)
        base.update(kw)
        return AmpParams(**base)

    def test_clean_run_has_no_warnings(self, engine_and_points):
        eng, _ = engine_and_points
        result = eng.analyze(self._params())
        sr = result.per_source["measurements"]
        assert sr.warnings == []

    def test_empty_ug2_filter_warns(self, engine_and_points):
        """The data hold one screen level and another is asked: the
        figures are of the curves of that level, and the warning says
        which (several levels mixed — see
        test_a_series_without_a_screen_mixes_no_levels.py)."""
        eng, _ = engine_and_points
        result = eng.analyze(self._params(ug2_filter=999.0))
        sr = result.per_source["measurements"]
        told = [w for w in sr.warnings
                if w["code"] == WARN_UG2_FILTER_OTHER_LEVEL]
        assert told and told[0]["level"] == pytest.approx(250.0)

    def test_dft_without_model_warns(self, engine_and_points):
        eng, _ = engine_and_points
        result = eng.analyze(self._params(hd_method=HD_METHOD_DFT))
        sr = result.per_source["measurements"]
        codes = {w["code"] for w in sr.warnings}
        assert WARN_DFT_NO_MODEL in codes

    def test_model_fallback_warns(self, engine_and_points):
        from lm19.amp_engine import AmpParams
        eng, _ = engine_and_points
        result = eng.analyze(self._params(sources=[MODEL_TYPE_KOREN]))
        sr = result.per_source["koren"]
        assert sr.model_fallback is True
        codes = {w["code"] for w in sr.warnings}
        assert WARN_MODEL_FALLBACK in codes

    def test_samples_the_mean_dissipation_left_open_are_said(self, monkeypatch):
        import lm19.amp_summaries as amp_summaries
        from lm19.amp_engine import SourceResult
        stage = SimpleNamespace(model=object(), line=None, bias=-7.0, ug2=250.0,
                                params=SimpleNamespace(ub=250.0))
        for left_open, said in (
                (3, [{"code": WARN_PA_AVG_NOT_CONVERGED, "n": 3}]), (0, [])):
            figures = {"pa_avg_mw": 1000.0, "n_not_converged": left_open}
            monkeypatch.setattr(
                amp_summaries, "compute_pa_avg", lambda *a, **k: figures)
            sr = SourceResult(dist={"half_swing": 3.0})
            amp_summaries.attach_anode(sr, stage)
            assert sr.pa_avg is figures and sr.warnings == said


# ── Report: ⚠ block + collect_warnings ───────────────────────────────

class TestReportWarningsBlock:

    def test_format_warnings_html_renders_lines(self):
        from app.amplifier_report import format_warnings_html
        lines = format_warnings_html(
            [{"code": WARN_DFT_NO_MODEL},
             {"code": WARN_PA_AVG_NOT_CONVERGED, "n": 3}])
        assert len(lines) == 2
        assert all("⚠" in line for line in lines)

    def test_unknown_code_stays_visible(self):
        from app.amplifier_report import warning_text
        assert warning_text({"code": "brand_new_code"}) == "brand_new_code"

    def test_source_results_html_contains_block(self):
        from app.amplifier_report import format_source_results
        from lm19.amp_engine import SourceResult
        sr = SourceResult(warnings=[{"code": WARN_DFT_NO_MODEL}])
        html = format_source_results(sr, pa_max=12.0)
        assert "⚠" in html

    def test_collect_warnings_prefixes_sources(self, qapp):
        from app.amplifier_tab import AmplifierTab
        from lm19.amp_engine import AnalysisResult, SourceResult
        tab = AmplifierTab()
        result = AnalysisResult()
        result.per_source["measurements"] = SourceResult(
            warnings=[{"code": WARN_DFT_NO_MODEL}])
        result.per_source["koren"] = SourceResult(
            warnings=[{"code": WARN_MODEL_FALLBACK, "source": MODEL_TYPE_KOREN}])
        out = tab.collect_warnings(result)
        assert len(out) == 2
        from app.amplifier_tab import source_label
        from lm19.constants import SOURCE_MEASUREMENTS
        tag = f"[{source_label(SOURCE_MEASUREMENTS)}]"
        assert any(text.startswith(tag) for text in out)


# ── Optimizer: refine warnings_out ───────────────────────────────────

class TestRefineWarningsOut:

    def _pt(self):
        from lm19.optimizer import OptPoint
        return OptPoint(ub=250.0, ug2=250.0, ug1=-8.0, ra=5.0,
                        thd=1.0, hd2=0.5, hd3=0.2, pout_mw=100.0,
                        pa_mw=1000.0, ia_0=30.0, ua_0=150.0,
                        amp_class="A", max_swing=4.0, half_swing=2.0)

    def test_refine_failed_recorded(self, monkeypatch):
        import lm19.optimizer as opt
        from lm19.tube_sim import quick_pentode
        monkeypatch.setattr(
            "scipy.optimize.minimize",
            lambda *a, **k: (_ for _ in ()).throw(ValueError("bad x0")))
        model, pts = quick_pentode("EL84")
        warnings_out: list = []
        r = opt.refine_optimum(self._pt(), pts, model,
                               opt.OptimizerConstraints(),
                               warnings_out=warnings_out)
        assert r is None
        assert warnings_out == [OPT_WARN_REFINE_FAILED]

    def test_nm_not_converged_recorded(self, monkeypatch):
        import lm19.optimizer as opt
        from lm19.tube_sim import quick_pentode

        class FakeResult:
            success = False
            fun = 1.0  # finite score, below PENALTY_SCORE
            nit = 400
            x = np.array([250.0, 250.0, -8.0, 5.0, 2.0])

        monkeypatch.setattr("scipy.optimize.minimize",
                            lambda *a, **k: FakeResult())
        model, pts = quick_pentode("EL84")
        warnings_out: list = []
        opt.refine_optimum(self._pt(), pts, model,
                           opt.OptimizerConstraints(),
                           warnings_out=warnings_out)
        assert warnings_out == [OPT_WARN_NM_NOT_CONVERGED]


# ── Status-bar indicator ─────────────────────────────────────────────

class TestWarningIndicator:

    @pytest.fixture()
    def sign(self, qapp):
        from app.warning_sign import WarningSign
        return WarningSign()

    def test_hidden_when_empty(self, sign):
        sign.tell("analysis", [])
        assert sign.isHidden()

    def test_counts_across_categories(self, sign):
        sign.tell("analysis", ["a", "b"])
        sign.tell("optimizer", ["c"])
        assert sign.text() == "⚠ 3"
        assert not sign.isHidden()
        # replacing a category recounts; clearing both hides
        sign.tell("analysis", [])
        assert sign.text() == "⚠ 1"
        sign.tell("optimizer", [])
        assert sign.isHidden()
        sign.close()

    def test_a_click_shows_them_all(self, sign, monkeypatch):
        from i18n_setup import t
        from PySide6.QtWidgets import QMessageBox
        shown = []
        monkeypatch.setattr(QMessageBox, "warning", lambda _parent, title, text: shown.append((title, text)))
        sign.tell("analysis", ["a", "b"])
        sign.tell("optimizer", ["c"])
        sign.click()
        (title, text), = shown
        assert title == t("warnbar.Dialog_title")
        assert [line.split()[-1] for line in text.split("\n") if "⚠" in line] == ["a", "b", "c"]
        sign.close()

    def test_startup_cap(self, sign):
        from app.warning_sign import _OF_THE_START_MAX
        msgs = [f"warn {i}" for i in range(_OF_THE_START_MAX + 10)]
        sign.tell_of_the_start(msgs)
        shown = sign.told["startup"]
        assert len(shown) == _OF_THE_START_MAX + 1  # + "…and N more"
        sign.close()


# ── Health: restore-failed flag reaches the dialog ───────────────────

def _make_payload(**kw):
    from lm19.scan.exceptions import HealthProtectionPayload, PROTECTION_OF_THE_ANODE
    base = dict(kind=PROTECTION_OF_THE_ANODE, ua=250.0, ug1=-7.0, ug2=250.0, ia_ma=60.0,
                ig2_ma=5.0, measured_w=15.0, limit_w=12.0,
                datasheet_max_w=12.0, safety_pct=100.0, step_idx=3,
                total_steps=5, start_ug1=-40.0, target_ug1=-7.0,
                tube_type="EL84", lamp_id="L1", topology=TOPOLOGY_PENTODE,
                ug2_mode=TOPOLOGY_PENTODE)
    base.update(kw)
    return HealthProtectionPayload(**base)


class TestATripInTheHold:
    """It was told as one on the way to the point: "at ramp step 1 of 1 (-7.0 V
    to -7.0 V)", ninety seconds after the tube had come there."""

    def _said(self, monkeypatch, **payload) -> str:
        import app.health_protection_dialog as hpd
        said = []
        monkeypatch.setattr(hpd.QMessageBox, "setInformativeText", lambda _box, text: said.append(text))
        monkeypatch.setattr(hpd.QMessageBox, "exec", lambda _box: 0)
        hpd.show_health_protection_dialog(None, _make_payload(**payload))
        return said[0]

    def test_it_says_so_and_when(self, qapp, monkeypatch):
        kind = i18n_setup.t("health.Protect_kind_pa")
        ramp = i18n_setup.t("health.Protect_step_line", step=3, total=5, start="-40.0", target="-7.0")
        hold = i18n_setup.t("health.Protect_hold_line", seconds="92", ug1="-7.0")
        runaway = i18n_setup.t("health.Protect_cause_runaway")
        in_the_hold, on_the_way = self._said(monkeypatch, held_s=92.4), self._said(monkeypatch)
        assert i18n_setup.t("health.Protect_intro_hold", kind=kind) in in_the_hold
        assert hold in in_the_hold and runaway in in_the_hold and ramp not in in_the_hold
        assert i18n_setup.t("health.Protect_intro", kind=kind) in on_the_way
        assert ramp in on_the_way and runaway not in on_the_way


class TestHealthRestoreFlag:

    def test_payload_default_false(self):
        assert _make_payload().ug1_restore_failed is False

    def test_dialog_shows_restore_failure_first(self, qapp, monkeypatch):
        from PySide6.QtWidgets import QMessageBox
        import app.health_protection_dialog as hpd
        captured = {}
        monkeypatch.setattr(QMessageBox, "exec", lambda self: None)
        orig = QMessageBox.setInformativeText
        monkeypatch.setattr(
            QMessageBox, "setInformativeText",
            lambda self, text: captured.setdefault("text", text))
        hpd.show_health_protection_dialog(
            None, _make_payload(ug1_restore_failed=True))
        marker = i18n_setup.t("health.Protect_restore_failed")
        assert captured["text"].startswith(marker)
        captured.clear()
        hpd.show_health_protection_dialog(None, _make_payload())
        assert marker not in captured["text"]


# ── Fitters: ModelFitResult.warnings ─────────────────────────────────

class TestFitterWarnings:

    def test_reefman_few_ug2_levels(self):
        from lm19.reefman import fit_reefman
        from lm19.tube_sim import quick_pentode
        _, pts = quick_pentode("EL84")
        # quick_pentode has a single Ug2 level — already < 3
        result = fit_reefman(pts, topology=TOPOLOGY_PENTODE)
        codes = {w["code"] for w in result.warnings}
        assert MODEL_WARN_REEFMAN_FEW_UG2 in codes

    @pytest.mark.parametrize("screens, warned", [
        ((200.0, 250.0, 50.0), True), ((200.0, 300.0, 50.0), False)],
        ids=["two levels", "three"])
    def test_reefman_wants_three_screen_levels(self, screens, warned):
        """The edge of the warning: two levels of the screen are too few to
        split the current between anode and screen, three are not."""
        from lm19.reefman import fit_reefman
        from lm19.tube_sim import ScanGrid, quick_pentode
        model, _ = quick_pentode("EL84")
        pts = model.generate_scan(ScanGrid(ua=(30, 300, 30), ug1=(-15, 0, 3),
                                           ug2=screens, uh=6.3, ih=0.76))
        result = fit_reefman(pts, topology=TOPOLOGY_PENTODE)
        codes = {w["code"] for w in result.warnings}
        assert (MODEL_WARN_REEFMAN_FEW_UG2 in codes) is warned

    @pytest.mark.parametrize("ua_top, warned", [(300.0, False), (120.0, True)])
    def test_dempwolf_wants_points_above_the_knee(self, ua_top, warned):
        """Without Ig2 the cathode is fitted by the points above the knee;
        a scan with next to none of them has to do with those below."""
        from lm19.dempwolf import fit_dempwolf
        from lm19.tube_sim import quick_pentode
        _, pts = quick_pentode("EL84")
        no_ig2 = [{k: v for k, v in p.items() if k != "ig2"} for p in pts
                  if p["ua"] <= ua_top]
        result = fit_dempwolf(no_ig2, topology=TOPOLOGY_PENTODE)
        codes = {w["code"] for w in result.warnings}
        assert (MODEL_WARN_DEMPWOLF_BELOW_KNEE in codes) is warned
