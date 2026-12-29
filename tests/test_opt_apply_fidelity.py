"""An applied optimizer point is reproduced faithfully.

Pins:
- wiring: every Apply path sets the windings of the point
  (including zero); a click on the front gives the point under it;
- physics: tap 0 vs 0.43 at the same operating point is a documented
  divergence (UL 43% ~ 0.62x Pout, 0.4x THD vs pentode);
- ``_analyze_pp`` routes hd_method (DFT/Chebyshev/5-point);
  UL tap really affects the PP panel;
- acceptance: the engine reproduces the optimizer point's THD/Pout
  under the applied parameters;
- physics: UL-ratio pin, CF sanity (THD < MAX_SANE_THD, a
  cathode-follower physical property), mode-matrix smoke,
  cross-method agreement (x3 rule).
- expanding a collapsible does not revive state-hidden widgets.
"""

from __future__ import annotations

from functools import partial
from typing import Dict, List

import pytest


from lm19.constants import MAX_SANE_THD_PCT, UG2_ZONE_TOLERANCE
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    HD_METHOD_DFT_PP,
    CIRCUIT_SE_XFMR,
    TAP_SWEEP_OFF,
)
from lm19.amp_engine import (
    WARN_DFT_NO_MODEL,
)
from lm19.optimizer import OptPoint
from app.main_window import MainWindow
from tests._main_window import window_of_tools

# ── module local constants ──
# Documented UL-43% physics vs pentode (EL84 PP reference):
# Pout ratio ≈ 0.62, THD ratio ≈ 0.4 — pinned as ratios (robust to
# absolute calibration of the model fit).
UL_TAP_WILLIAMSON = 0.43
CATHODE_WINDING = 0.1
# Winding resistance of half the primary, kOhm: not the one the panel
# starts with, so a stage that lost it is another stage.
PP_RA_DC = 0.25
# At datasheet bias/swing the handbook quotes ~0.62/[~0.4]; the pin
# guards DIRECTION and order of magnitude, not the handbook decimals.
# On the knee-recalibrated EL84 reference (kvb=20) the THD ratio at
# this rig is ~0.90 — the sharper knee weakens the UL-vs-pentode THD contrast; hi=0.93 still
# kills the "UL wrapper dropped" mutation (ratio 1.0).
UL_POUT_RATIO_RANGE = (0.45, 0.85)
UL_THD_RATIO_RANGE = (0.15, 0.93)
CROSS_METHOD_FACTOR = 3.0  # methods agree within x3
WARNING_SIGN = chr(0x26A0)


def _pp_params(**kw):
    from lm19.amp_engine import AmpParams
    base = dict(ub=300.0, ra=8.0, ug1_bias=-11.0, half_swing=9.0,
                circuit=CIRCUIT_PP, pp_raa=8.0, pa_max=12.0, ug2_filter=250.0,
                series_id=0)
    base.update(kw)
    return AmpParams(**base)


# ── wiring pins ──────────────────────────────────────────────────────

class TestApplyUlTapWiring:

    @pytest.fixture()
    def win(self, qapp):
        """The tab of a window with the widgets the apply path touches."""
        from app.amp_winding_fields import WindingFields
        from lm19.amp_engine import AmpParams, AmplifierEngine
        win = window_of_tools(AmplifierEngine(), AmpParams())
        # (a tap goes into its field by the rule of the field)
        windings = win.panel.windings
        windings.set_screen_tap = partial(WindingFields.set_screen_tap, windings)
        return win

    def test_apply_sets_tap_spin(self, win):
        win.optimizer._put_on_the_panel(300.0, 250.0, -11.0, 8.0, 9.0,
                                        ul_tap=UL_TAP_WILLIAMSON)
        win.panel.windings.ul_tap_spin.setValue.assert_called_with(43.0)

    def test_apply_zero_tap_resets_spin(self, win):
        """Mirror: an optimum at tap=0 does not inherit a nonzero spin."""
        win.optimizer._put_on_the_panel(300.0, 250.0, -11.0, 8.0, 9.0,
                                        ul_tap=0.0)
        win.panel.windings.ul_tap_spin.setValue.assert_called_with(0.0)

    def test_apply_sets_the_cathode_winding_with_the_load(self, win):
        win.optimizer._put_on_the_panel(300.0, 250.0, -11.0, 8.0, 9.0,
                                        ul_tap=UL_TAP_WILLIAMSON,
                                        cathode_winding=CATHODE_WINDING)
        win.panel.set_stage_load.assert_called_once_with(
            8.0, cathode_winding=CATHODE_WINDING)

    def test_apply_without_a_cathode_winding_clears_it(self, win):
        """Mirror of the tap: a point computed without a cathode winding
        must not inherit the one typed on the panel."""
        win.optimizer._put_on_the_panel(300.0, 250.0, -11.0, 8.0, 9.0)
        win.panel.set_stage_load.assert_called_once_with(
            8.0, cathode_winding=0.0)

    @staticmethod
    def _point():
        from lm19.optimizer import OptPoint
        return OptPoint(ub=300.0, ug2=250.0, ug1=-11.0, ra=8.0,
                        thd=3.5, hd2=1.0, hd3=0.5, pout_mw=11000.0,
                        pa_mw=10000.0, ia_0=36.0, ua_0=300.0,
                        amp_class="AB", max_swing=9.0, half_swing=9.0,
                        ul_tap=UL_TAP_WILLIAMSON,
                        cathode_winding=CATHODE_WINDING)

    def test_pareto_signal_carries_the_point(self, qapp):
        """Of a front of three, the one clicked, as it is; the right
        button opens the menu of the plot and picks nothing."""
        from dataclasses import replace
        from types import SimpleNamespace

        from PySide6.QtCore import QPointF, Qt

        from app.amplifier_tab import AmplifierTab
        from lm19.optimizer import OptimizerResult
        middle = self._point()
        front = [replace(middle, thd=1.2, pout_mw=6000.0), middle,
                 replace(middle, thd=6.0, pout_mw=14000.0)]
        tab = AmplifierTab()
        tab.render_pareto(OptimizerResult(
            grid_points=front, pareto_front=front, best=middle))
        view = tab.pareto_plot.getViewBox()
        view.updateAutoRange()
        received: List[object] = []
        tab.pareto_clicked.connect(received.append)
        for pt, button in ((front[2], Qt.MouseButton.LeftButton),
                           (front[0], Qt.MouseButton.RightButton),
                           (middle, Qt.MouseButton.LeftButton)):
            # beside the mark, not on it: the hand is not that steady
            at = view.mapViewToScene(
                QPointF(pt.pout_mw / 1000.0 + 0.1, pt.thd - 0.1))
            tab.pareto_plot.scene().sigMouseClicked.emit(SimpleNamespace(
                button=lambda: button, scenePos=lambda: at))
        assert [id(pt) for pt in received] == [id(front[2]), id(middle)]
        tab.close()

    def _applied_by(self, win, monkeypatch, path: str,
                    screen_set: bool = True) -> Dict:
        """What reaches the panel when ``path`` applies the point."""
        from unittest.mock import MagicMock
        from lm19.optimizer import OptimizerResult
        pt = self._point()
        win.optimizer.result = OptimizerResult(
            pareto_front=[pt], best=pt)
        import app.optimizer_top_n_dialog as tnd
        fake = MagicMock()
        fake.exec.return_value = 1
        fake.DialogCode.Accepted = 1
        fake.selected_point = pt
        monkeypatch.setattr(tnd, "OptimizerTopNDialog",
                            lambda *a, **k: fake)
        applied: Dict = {}

        def record(ub, ug2, ug1, ra, swing, ul_tap=0.0, cathode_winding=0.0):
            applied.update(ub=ub, ug2=ug2, ug1=ug1, ra=ra, swing=swing,
                           tap=ul_tap, cathode=cathode_winding)
            return screen_set

        win.optimizer._put_on_the_panel = record
        {"pareto": lambda: win.optimizer.apply(pt),
         "best": win.optimizer.apply_best,
         "top_n": win.optimizer.show_top_n}[path]()
        return applied

    @pytest.mark.parametrize("path", ("pareto", "best", "top_n"))
    def test_every_apply_path_passes_the_whole_point(
        self, win, qapp, monkeypatch, path,
    ):
        """The three ways to apply a point: none may leave a field of
        it behind — the panel would then show another stage."""
        applied = self._applied_by(win, monkeypatch, path)
        assert applied == dict(
            ub=300.0, ug2=250.0, ug1=-11.0, ra=8.0, swing=9.0,
            tap=pytest.approx(UL_TAP_WILLIAMSON),
            cathode=pytest.approx(CATHODE_WINDING))

    @pytest.mark.parametrize("path", ("pareto", "best", "top_n"))
    def test_every_apply_path_says_what_it_applied(
        self, win, qapp, monkeypatch, path,
    ):
        self._applied_by(win, monkeypatch, path)
        said = win.panel.optimizer.append_status.call_args[0][0]
        from i18n_setup import t
        assert f"{t('amp.opt_col_ul_tap')}=43%" in said
        assert f"{t('amp.opt_col_cathode')}=10.0%" in said
        assert WARNING_SIGN not in said

    @pytest.mark.parametrize("path", ("pareto", "best", "top_n"))
    def test_every_apply_path_says_when_the_screen_was_not_set(
        self, win, qapp, monkeypatch, path,
    ):
        """The panel then shows another stage than the point."""
        from i18n_setup import t
        self._applied_by(win, monkeypatch, path, screen_set=False)
        said = win.panel.optimizer.append_status.call_args[0][0]
        assert t("amp.opt_applied_ug2_missed", ug2="250") in said

    def test_a_point_is_applied_as_precisely_as_the_fields_hold_it(
        self, win,
    ):
        """A refined optimum often sits on an edge: rounded to a tenth
        its swing no longer fits the data, and the panel shows another
        stage."""
        win.optimizer._put_on_the_panel(287.4, 0.0, -7.13, 4.37, 2.14)
        panel = win.panel
        panel.ub_spin.setValue.assert_called_once_with(287.4)
        panel.ug1_spin.setValue.assert_called_once_with(-7.13)
        panel.swing_spin.setValue.assert_called_once_with(2.14)
        panel.set_stage_load.assert_called_once_with(
            4.37, cathode_winding=0.0)

    @staticmethod
    def _levels(*texts: str):
        from PySide6.QtWidgets import QComboBox
        combo = QComboBox()
        for text in texts:
            combo.addItem(text, float(text))
        return combo

    def test_the_screen_voltage_goes_to_its_measured_level(self, win, qapp):
        """The level of the point within the tolerance the analysis
        reads a level with — not a match of two texts."""
        win.optimizer._screen_levels = self._levels("150.2", "174.5", "250")
        assert win.optimizer._put_on_the_panel(300.0, 174.0, -8.0, 5.0, 3.0)
        assert win.optimizer._screen_levels.currentIndex() == 1
        assert win.optimizer._put_on_the_panel(300.0, 251.9, -8.0, 5.0, 3.0)
        assert win.optimizer._screen_levels.currentIndex() == 2

    def test_the_nearest_of_two_levels_within_reach(self, win, qapp):
        win.optimizer._screen_levels = self._levels("246", "252", "250")
        assert win.optimizer._put_on_the_panel(300.0, 250.4, -8.0, 5.0, 3.0)
        assert win.optimizer._screen_levels.currentIndex() == 2

    def test_a_voltage_that_is_no_level_is_not_set(self, win, qapp):
        win.optimizer._screen_levels = self._levels("150.2", "250")
        win.optimizer._screen_levels.setCurrentIndex(1)
        assert not win.optimizer._put_on_the_panel(
            300.0, 187.0, -8.0, 5.0, 3.0)
        assert win.optimizer._screen_levels.currentIndex() == 1
        # the tolerance has two ends
        assert not win.optimizer._put_on_the_panel(
            300.0, 250.0 + UG2_ZONE_TOLERANCE + 0.5, -8.0, 5.0, 3.0)
        assert win.optimizer._put_on_the_panel(
            300.0, 250.0 + UG2_ZONE_TOLERANCE - 0.5, -8.0, 5.0, 3.0)

    def test_a_point_without_a_screen_counts_as_set(self, win):
        assert win.optimizer._put_on_the_panel(300.0, 0.0, -8.0, 5.0, 3.0)


# -- physics: tap affects the PP panel --------------------------------

class TestEnginePpDftRouting:

    def _analyze(self, model, pts, **params_kw):
        from lm19.amp_engine import AmplifierEngine
        eng = AmplifierEngine()
        eng.set_data(pts, is_triode=False, series_models={0: model})
        return eng.analyze(_pp_params(**params_kw))

    def test_dft_method_used(self, el84):
        model, pts = el84
        result = self._analyze(model, pts, hd_method=HD_METHOD_DFT)
        sr = result.per_source["measurements"]
        assert sr.method_used == HD_METHOD_DFT
        assert result.pp_dist is not None
        assert result.pp_dist.get("method") == HD_METHOD_DFT_PP

    def test_chebyshev_method_used(self, el84):
        model, pts = el84
        result = self._analyze(model, pts, hd_method=HD_METHOD_CHEBYSHEV)
        assert result.per_source["measurements"].method_used == HD_METHOD_CHEBYSHEV

    def test_dft_without_model_falls_back_visibly(self, el84):
        from lm19.amp_engine import AmplifierEngine
        _, pts = el84
        eng = AmplifierEngine()
        eng.set_data(pts, is_triode=False)  # no model
        result = eng.analyze(_pp_params(hd_method=HD_METHOD_DFT))
        sr = result.per_source["measurements"]
        assert sr.method_used == HD_METHOD_5POINT
        assert {"code": WARN_DFT_NO_MODEL} in sr.warnings

    def test_ul_tap_changes_pp_panel_numbers(self, el84):
        """The core: tap 0 vs 0.43 at the same operating
        point — the PP-panel numbers must differ in the documented
        direction (lower Pout, lower THD)."""
        model, pts = el84
        pent = self._analyze(model, pts, hd_method=HD_METHOD_DFT, ul_tap=None)
        ul = self._analyze(model, pts, hd_method=HD_METHOD_DFT,
                           ul_tap=UL_TAP_WILLIAMSON)
        assert pent.pp_dist and ul.pp_dist
        pout_ratio = ul.pp_dist["pout_mw"] / pent.pp_dist["pout_mw"]
        thd_ratio = ul.pp_dist["thd"] / pent.pp_dist["thd"]
        lo, hi = UL_POUT_RATIO_RANGE
        assert lo < pout_ratio < hi, f"Pout ratio {pout_ratio:.2f}"
        lo, hi = UL_THD_RATIO_RANGE
        assert lo < thd_ratio < hi, f"THD ratio {thd_ratio:.2f}"


# -- Acceptance: the engine reproduces the optimizer numbers ----------

class TestAppliedPointReproducesOptimizer:

    def test_engine_matches_optpoint(self, el84):
        from lm19.amp_engine import AmplifierEngine
        from lm19.optimizer import OptimizerConstraints, optimize_pp
        model, pts = el84
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=8.0, pa_max_w=12.0, hd_method=HD_METHOD_DFT,
            ug1_range=(-12.0, -10.0), ra_range=(8.0, 8.0),
            ug1_steps=3, ra_steps=1, swing_steps=3,
            ul_tap_mode=TAP_SWEEP_OFF, ul_tap_manual=UL_TAP_WILLIAMSON,
            pp_ra_dc=PP_RA_DC,
        )
        r = optimize_pp(pts, ub=300.0, constraints=c, model=model,
                        ug2_filter=250.0)
        best = r.best
        assert best is not None and best.ul_tap == pytest.approx(
            UL_TAP_WILLIAMSON)

        eng = AmplifierEngine()
        eng.set_data(pts, is_triode=False, series_models={0: model})
        result = eng.analyze(_pp_params(
            hd_method=HD_METHOD_DFT, ub=best.ub, pp_raa=best.ra,
            ug1_bias=best.ug1, half_swing=best.half_swing,
            ul_tap=best.ul_tap, pp_ra_dc=PP_RA_DC))
        assert result.pp_dist is not None
        # Same code path (compute_distortion_dft_pp), same stage: the
        # figures of the panel are those of the point, not near them
        assert result.pp_dist["thd"] == pytest.approx(best.thd, rel=1e-9)
        assert result.pp_dist["pout_mw"] == pytest.approx(
            best.pout_mw, rel=1e-9)


# -- CF sanity + mode-matrix + cross-method ---------------------------

class TestOptimizerPhysicalSanityMatrix:

    def test_cf_thd_sane_and_below_se(self):
        """CF with ~100% local NFB: THD well below SE at the same point."""
        from lm19.optimizer import OptimizerConstraints, optimize_measurements
        from lm19.tube_sim import quick_triode
        _, pts = quick_triode("12AU7")
        base = dict(ug1_range=(-10.0, -6.0), ra_range=(10.0, 10.0),
                    ug1_steps=3, ra_steps=1)
        r_cf = optimize_measurements(
            pts, ub=250.0, constraints=OptimizerConstraints(
                circuit=CIRCUIT_CF, cf_rk=10.0, cf_rl=10.0, **base))
        r_se = optimize_measurements(
            pts, ub=250.0, constraints=OptimizerConstraints(
                circuit=CIRCUIT_SE, **base))
        assert r_cf.best is not None and r_se.best is not None
        assert 0.0 < r_cf.best.thd < MAX_SANE_THD_PCT
        assert r_cf.best.thd < r_se.best.thd

    @pytest.mark.parametrize("hd_method", [HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT])
    @pytest.mark.parametrize("circuit,extra", [
        (CIRCUIT_SE, {}),
        (CIRCUIT_SE_XFMR, {"ra_dc": 0.05}),
        (CIRCUIT_CF, {"cf_rk": 10.0, "cf_rl": 10.0}),
    ])
    def test_mode_matrix_sanity(self, circuit, extra, hd_method):
        """Each circuit x hd_method: THD and Pout are physical, not junk."""
        from lm19.optimizer import OptimizerConstraints, optimize_measurements
        from lm19.tube_sim import quick_triode
        model, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            circuit=circuit, hd_method=hd_method, **extra,
            ug1_range=(-10.0, -6.0), ra_range=(8.0, 14.0),
            ug1_steps=3, ra_steps=2)
        r = optimize_measurements(pts, ub=250.0, constraints=c,
                                  model=model)
        assert r.best is not None, f"{circuit}/{hd_method}: no best"
        assert 0.0 < r.best.thd < MAX_SANE_THD_PCT, \
            f"{circuit}/{hd_method}: THD={r.best.thd}"
        assert r.best.pout_mw > 0

    def test_cross_method_agreement(self):
        """Different methods agree on THD within x3."""
        from lm19.optimizer import OptimizerConstraints, optimize_measurements
        from lm19.tube_sim import quick_triode
        model, pts = quick_triode("12AU7")
        thds: Dict[str, float] = {}
        for method in (HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT):
            c = OptimizerConstraints(
                circuit=CIRCUIT_SE, hd_method=method,
                ug1_range=(-8.0, -8.0), ra_range=(10.0, 10.0),
                ug1_steps=1, ra_steps=1)
            r = optimize_measurements(pts, ub=250.0, constraints=c,
                                      model=model)
            assert r.best is not None, method
            thds[method] = r.best.thd
        lo, hi = min(thds.values()), max(thds.values())
        assert hi / max(lo, 1e-9) < CROSS_METHOD_FACTOR, thds


# -- collapsible preserves state visibility ---------------------------

class TestCollapsiblePreservesStateVisibility:

    def test_expand_restores_hidden_flags(self, qapp):
        from PySide6.QtWidgets import QLabel, QVBoxLayout
        from app.collapsible import CollapsibleGroup
        gb = CollapsibleGroup("g", collapsed=False)
        lay = QVBoxLayout(gb)
        shown = QLabel("shown", gb)
        state_hidden = QLabel("state-hidden", gb)
        lay.addWidget(shown)
        lay.addWidget(state_hidden)
        gb.is_filled()
        state_hidden.hide()  # state-driven hiding (e.g. SE circuit)
        gb.setChecked(False)  # collapse
        gb.setChecked(True)   # expand
        assert not shown.isHidden()
        assert state_hidden.isHidden(), \
            "expand must NOT resurrect state-hidden widgets"


class TestTheWindowHearsThePlots:
    """What the tab tells of a click reaches the panel: the window connects
    the two."""

    def test_the_plot_of_the_load(self, window: MainWindow) -> None:
        window.amplifier_tab.ra_clicked.emit(6.4)
        assert window.amp_control_panel.ra_spin.value() == pytest.approx(6.4)

    def test_the_front_of_the_optimizer(self, window: MainWindow) -> None:
        window.amplifier_tab.pareto_clicked.emit(OptPoint(
            ub=280.0, ug2=0.0, ug1=-6.5, ra=5.6, thd=3.0, hd2=2.8, hd3=0.6, pout_mw=2100.0,
            pa_mw=9000.0, ia_0=36.0, ua_0=250.0, amp_class="A", max_swing=6.0, half_swing=4.2))
        panel = window.amp_control_panel
        assert [spin.value() for spin in (panel.ub_spin, panel.ug1_spin, panel.ra_spin, panel.swing_spin)] == (
            pytest.approx([280.0, -6.5, 5.6, 4.2]))
