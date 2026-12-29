"""What the optimizer and its panel show is complete.

Pins:
- (1) ul_tap is visible in the best status, the Applied line and the
  Pareto tooltip;
- (2) the best status carries Pa and the class;
- (3) mismatched PP (points_b) does not slip onto model paths: data
  composite + ``dft_mismatched_pair`` warning, UL sweep unavailable;
- (4) known error codes are translated (with advice), unknown — raw;
- (5) the panel shows Ua_pp (min-max), Ia range, drive Vpp, P1
  fundamental (DFT) and per-tube Iq (PP).
"""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import MagicMock

import pytest



import i18n_setup
from lm19.amplifier.constants import (
    HD_METHOD_CHEBYSHEV_MODEL_PP,
    CIRCUIT_PP,
    HD_METHOD_5POINT,
    HD_METHOD_DFT,
    HD_METHOD_DFT_PP,
)
from lm19.label_formats import ESTIMATE_MARK
from lm19.optimizer import (
    OPT_ERR_NO_VALID_POINTS,
    OPT_WARN_DFT_MISMATCHED_PAIR,
    OptimizerConstraints,
)
from tests._main_window import window_after_a_run


def _pt(**kw):
    from lm19.optimizer import OptPoint
    base = dict(ub=300.0, ug2=250.0, ug1=-11.0, ra=8.0,
                thd=3.5, hd2=1.0, hd3=0.5, pout_mw=11000.0,
                pa_mw=10500.0, ia_0=36.0, ua_0=300.0,
                amp_class="AB", max_swing=9.0, half_swing=9.0,
                ul_tap=0.43)
    base.update(kw)
    return OptPoint(**base)




@pytest.fixture()
def win(qapp):
    return window_after_a_run()


def _tap(text: str = "") -> str:
    """The screen tap as the status names it."""
    return f"{i18n_setup.t('amp.opt_col_ul_tap')}={text}"


def _cathode(text: str = "") -> str:
    """The cathode winding as the status names it."""
    return f"{i18n_setup.t('amp.opt_col_cathode')}={text}"


# -- (1)/(2) best status ----------------------------------------------

class TestWhatTheRunWasAsked:
    """... goes with its result: the report tells it, and not the limits the
    panel holds by the time it is written ("Pa max 6 W" over 9.16 W)."""

    def test_is_kept_beside_the_result(self, win):
        from lm19.optimizer import OptimizerResult
        asked = OptimizerConstraints(pa_max_w=12.0, pg2_max_w=2.0)
        win.optimizer.asked_now = asked
        win.optimizer._on_finished(OptimizerResult(grid_points=[_pt()], best=_pt()))
        assert win.optimizer.asked is asked

    def test_a_run_without_a_point_keeps_none(self, win):
        from lm19.optimizer import OptimizerResult
        win.optimizer.asked_now = OptimizerConstraints()
        win.optimizer._on_finished(OptimizerResult())
        assert win.optimizer.result is None and win.optimizer.asked is None

    def test_and_goes_with_it(self, win):
        from lm19.optimizer import OptimizerResult
        win.optimizer.asked_now = OptimizerConstraints()
        win.optimizer._on_finished(OptimizerResult(grid_points=[_pt()], best=_pt()))
        win.optimizer.forget_the_result()
        assert win.optimizer.result is None and win.optimizer.asked is None


class TestBestStatusCompleteness:

    def test_status_carries_pa_class_and_tap(self, win):
        from lm19.optimizer import OptimizerResult
        result = OptimizerResult(grid_points=[_pt()], best=_pt())
        win.optimizer._on_finished(result)
        status = win.panel.optimizer.set_status.call_args[0][0]
        assert "Pa=10.50W" in status
        assert f"{i18n_setup.t('amp.opt_col_class')} AB" in status
        assert _tap("43%") in status

    def test_pentode_point_no_ul_noise(self, win):
        from lm19.optimizer import OptimizerResult
        pt = _pt(ul_tap=0.0)
        result = OptimizerResult(grid_points=[pt], best=pt)
        win.optimizer._on_finished(result)
        status = win.panel.optimizer.set_status.call_args[0][0]
        assert _tap() not in status
        assert _cathode() not in status

    def test_status_carries_the_cathode_winding(self, win):
        from lm19.optimizer import OptimizerResult
        pt = _pt(ul_tap=0.0, cathode_winding=0.125)
        result = OptimizerResult(grid_points=[pt], best=pt)
        win.optimizer._on_finished(result)
        status = win.panel.optimizer.set_status.call_args[0][0]
        assert _cathode("12.5%") in status
        assert _tap() not in status

    def test_a_reversed_screen_winding_is_shown(self, win):
        """A negative tap is a winding like any other — hiding it would
        make the best point look like a plain pentode."""
        from lm19.optimizer import OptimizerResult
        pt = _pt(ul_tap=-0.3)
        result = OptimizerResult(grid_points=[pt], best=pt)
        win.optimizer._on_finished(result)
        status = win.panel.optimizer.set_status.call_args[0][0]
        assert _tap("-30%") in status


# ── ① Applied + tooltip ──────────────────────────────────────────────

class TestAppliedCarriesTap:

    def test_applied_line_shows_tap(self, win):
        win.optimizer._put_on_the_panel = lambda *a, **k: None
        win.optimizer.apply(_pt())
        msg = win.panel.optimizer.append_status.call_args[0][0]
        assert _tap("43%") in msg

    def test_pareto_tooltip_shows_the_windings(self, qapp):
        """The tooltip of the nearest point names what it was computed
        with: tap (also a reversed one) and cathode winding."""
        from app.amplifier_tab import AmplifierTab
        tab = AmplifierTab()
        tab.pareto_plot.points = [_pt(ul_tap=-0.3, cathode_winding=0.125)]

        class _View:
            @staticmethod
            def sceneBoundingRect():
                class _Rect:
                    @staticmethod
                    def contains(_pos):
                        return True
                return _Rect()

            @staticmethod
            def mapSceneToView(_pos):
                class _Point:
                    @staticmethod
                    def x():
                        return 11.0

                    @staticmethod
                    def y():
                        return 3.5
                return _Point()

        tab.pareto_plot.getViewBox = lambda: _View()
        tab.pareto_plot.on_mouse_moved((None,))
        text = tab.pareto_plot.readout.text()
        assert _tap("-30%") in text and _cathode("12.5%") in text

# ── the anode power read past the scan ───────────────────────────────

class TestAnEstimatedPowerSaysSoWhereverItIsPrinted:
    """The table marked it, and the status line, the box beside the cursor and
    the report printed the same figure as a measured one. (The table:
    test_the_power_the_optimizer_offers.py, the report: test_amp_report_pdf.py.)"""

    def test_the_status_line(self, win):
        from lm19.optimizer import OptimizerResult
        for beyond_v, told in ((40.0, f"Pa{ESTIMATE_MARK}10.50W"), (0.0, "Pa=10.50W")):
            pt = _pt(rest_beyond_scan_v=beyond_v)
            win.optimizer._on_finished(OptimizerResult(grid_points=[pt], best=pt))
            status = win.panel.optimizer.set_status.call_args[0][0]
            assert told in status

    def test_the_box_beside_the_cursor(self, qapp, monkeypatch):
        from app.amplifier_tab import AmplifierTab
        tab = AmplifierTab()
        view = MagicMock()
        view.sceneBoundingRect.return_value.contains.return_value = True
        at = view.mapSceneToView.return_value
        at.x.return_value, at.y.return_value = 11.0, 3.5
        monkeypatch.setattr(tab.pareto_plot, "getViewBox", lambda: view)
        for beyond_v, told in ((40.0, f"Pa{ESTIMATE_MARK}10.50W"), (0.0, "Pa=10.50W")):
            tab.pareto_plot.points = [_pt(rest_beyond_scan_v=beyond_v)]
            tab.pareto_plot.on_mouse_moved((None,))
            assert told in tab.pareto_plot.readout.text()

    @pytest.mark.parametrize("screen_mw, beyond_v, told", [
        (1330.0, 0.0, "Pg2=1.33W"), (1330.0, 40.0, f"Pg2{ESTIMATE_MARK}1.33W"), (0.0, 0.0, "")])
    def test_the_screen_stands_beside_the_anode(self, qapp, win, monkeypatch,
                                                screen_mw, beyond_v, told):
        """Of a tube that has one: it is the electrode with the least to spare.
        Read past the scan it is as much of an estimate."""
        from app.amplifier_tab import AmplifierTab
        from app.optimizer_top_n_dialog import OptimizerTopNDialog
        from lm19.optimizer import OptimizerResult
        pt = _pt(pg2_mw=screen_mw, rest_beyond_scan_v=beyond_v)
        win.optimizer._on_finished(OptimizerResult(grid_points=[pt], best=pt))
        status = win.panel.optimizer.set_status.call_args[0][0]
        tab = AmplifierTab()
        view = MagicMock()
        view.sceneBoundingRect.return_value.contains.return_value = True
        at = view.mapSceneToView.return_value
        at.x.return_value, at.y.return_value = 11.0, 3.5
        monkeypatch.setattr(tab.pareto_plot, "getViewBox", lambda: view)
        tab.pareto_plot.points = [pt]
        tab.pareto_plot.on_mouse_moved((None,))
        for text in (status, tab.pareto_plot.readout.text()):
            assert (told in text) if told else ("Pg2" not in text)
        table = OptimizerTopNDialog([pt]).table
        shown = [table.item(0, column).text() for column in range(table.columnCount())
                 if not table.isColumnHidden(column)]
        assert (told.replace("Pg2", "").lstrip("=").replace("W", " W").replace(
            ESTIMATE_MARK, f"{ESTIMATE_MARK} ") in shown) is bool(told)

    def test_whoever_prints_the_power_of_a_point_asks_for_its_sign(self):
        """Every function of the interface that reads it."""
        readers = {}
        for path in sorted((Path(__file__).parent.parent / "app").rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                inside = list(ast.walk(node))
                if any(isinstance(n, ast.Attribute) and n.attr == "pa_mw" for n in inside):
                    readers[f"{path.name}:{node.name}"] = any(
                        isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                        and n.func.id == "dissipation_sign" for n in inside)
        assert len(readers) >= 3, readers
        assert [name for name, asks in readers.items() if not asks] == []


# ── a point under its signal ─────────────────────────────────────────

class TestWhatAPointTakesUnderItsSignal:
    """The screens of a pair in class AB rest at a tenth of a watt and work at
    two: the limit of the card is held against both, and both are told."""

    WORKS_HOTTER = dict(pa_mw=2330.0, pa_signal_mw=4350.0, pg2_mw=80.0, pg2_signal_mw=1900.0)
    RESTS_HOTTER = dict(pa_mw=11000.0, pa_signal_mw=7000.0, pg2_mw=1500.0, pg2_signal_mw=1400.0)

    def _told_of(self, win, monkeypatch, pt):
        """The status line of the best point, and the box beside the cursor."""
        from app.amplifier_tab import AmplifierTab
        from lm19.optimizer import OptimizerResult
        win.optimizer._on_finished(OptimizerResult(grid_points=[pt], best=pt))
        tab = AmplifierTab()
        view = MagicMock()
        view.sceneBoundingRect.return_value.contains.return_value = True
        at = view.mapSceneToView.return_value
        at.x.return_value, at.y.return_value = 11.0, 3.5
        monkeypatch.setattr(tab.pareto_plot, "getViewBox", lambda: view)
        tab.pareto_plot.points = [pt]
        tab.pareto_plot.on_mouse_moved((None,))
        return win.panel.optimizer.set_status.call_args[0][0], tab.pareto_plot.readout.text()

    def test_stands_beside_what_it_takes_at_rest(self, qapp, win, monkeypatch):
        t = i18n_setup.t
        for text in self._told_of(win, monkeypatch, _pt(**self.WORKS_HOTTER)):
            assert "Pa=2.33W" + t("amp.opt_under_signal", watts="4.35") in text
            assert "Pg2=0.08W" + t("amp.opt_under_signal", watts="1.90") in text

    def test_unless_it_is_hottest_at_rest(self, qapp, win, monkeypatch):
        for text in self._told_of(win, monkeypatch, _pt(**self.RESTS_HOTTER)):
            assert "Pa=11.00W" in text and "7.00" not in text and "1.40" not in text

    def test_the_table_of_the_best_has_both_in_the_tooltip(self, qapp):
        from app.optimizer_top_n_dialog import OptimizerTopNDialog
        t = i18n_setup.t
        table = OptimizerTopNDialog([_pt(**self.WORKS_HOTTER)]).table
        tips = [table.item(0, column).toolTip() for column in range(table.columnCount())]
        assert t("amp.opt_power_tip", rest="2.33", signal="4.35") in tips
        assert t("amp.opt_power_tip", rest="0.08", signal="1.90") in tips


# ── ③ mismatched pair ────────────────────────────────────────────────

class TestMismatchedPairVisible:

    def test_dft_mismatched_falls_back_with_warning(self):
        from lm19.optimizer import OptimizerConstraints, optimize_pp
        from lm19.tube_sim import quick_pentode
        model, pts = quick_pentode("EL84")
        pts_b = [dict(p) for p in pts]
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=8.0, pa_max_w=12.0, hd_method=HD_METHOD_DFT,
            ug1_range=(-12.0, -10.0), ra_range=(8.0, 8.0),
            ug1_steps=2, ra_steps=1, swing_steps=2)
        r = optimize_pp(pts, ub=300.0, constraints=c, model=model,
                        points_b=pts_b, ug2_filter=250.0)
        assert OPT_WARN_DFT_MISMATCHED_PAIR in r.warnings
        # model labels are unacceptable — computed from data
        for p in r.grid_points:
            assert p.hd_method not in (HD_METHOD_DFT_PP, HD_METHOD_CHEBYSHEV_MODEL_PP), \
                p.hd_method

    def test_matched_dft_still_model_path(self):
        from lm19.optimizer import OptimizerConstraints, optimize_pp
        from lm19.tube_sim import quick_pentode
        model, pts = quick_pentode("EL84")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=8.0, pa_max_w=12.0, hd_method=HD_METHOD_DFT,
            ug1_range=(-12.0, -10.0), ra_range=(8.0, 8.0),
            ug1_steps=2, ra_steps=1, swing_steps=2)
        r = optimize_pp(pts, ub=300.0, constraints=c, model=model,
                        ug2_filter=250.0)
        assert OPT_WARN_DFT_MISMATCHED_PAIR not in r.warnings
        assert any(p.hd_method == HD_METHOD_DFT_PP for p in r.grid_points)


# ── ④ error codes ────────────────────────────────────────────────────

class TestErrorCodesTranslated:

    def test_known_code_gets_advice(self, win):
        win.optimizer._on_error(OPT_ERR_NO_VALID_POINTS)
        msg = win.panel.optimizer.set_status.call_args[0][0]
        assert OPT_ERR_NO_VALID_POINTS not in msg  # translated, not raw
        assert "Ug2" in msg                  # advice present

    def test_unknown_text_stays_raw(self, win):
        win.optimizer._on_error("SerialException: port lost")
        msg = win.panel.optimizer.set_status.call_args[0][0]
        assert "port lost" in msg


# -- (5) panel swing block --------------------------------------------

class TestSwingBlockInPanel:

    def test_se_dft_shows_upp_ia_drive_p1(self):
        from app.amplifier_report import format_source_results
        from lm19.amp_engine import SourceResult
        sr = SourceResult(dist={
            "thd": 2.0, "hd2": 1.5, "hd3": 0.5, "pout_mw": 1200.0,
            "ug1_0": -8.0, "ua_0": 180.0, "ia_0": 25.0,
            "amp_class": "A", "half_swing": 4.0,
            "ua_min": 60.0, "ua_max": 290.0,
            "i_min": 5.0, "i_max": 45.0,
            "pout_fund_mw": 1100.0, "method": HD_METHOD_DFT,
        })
        html = format_source_results(sr, pa_max=12.0)
        for line in (
            i18n_setup.t("amp.swing_ua_line", upp="230", lo="60", hi="290"),
            i18n_setup.t("amp.swing_ia_line", lo="5.0", hi="45.0"),
            i18n_setup.t("amp.drive_line", half="4.0", vpp="8.0"),
            i18n_setup.t("amp.p1_line", p1="1.100"),
        ):
            assert line in html, line

    def test_missing_fields_no_crash(self):
        from app.amplifier_report import format_source_results
        from lm19.amp_engine import SourceResult
        sr = SourceResult(dist={
            "thd": 2.0, "hd2": 1.5, "hd3": 0.5, "pout_mw": 1200.0,
            "ug1_0": -8.0, "ua_0": 180.0, "ia_0": 25.0,
            "amp_class": "A", "half_swing": 4.0, "method": HD_METHOD_5POINT,
        })
        html = format_source_results(sr, pa_max=12.0)
        # the drive line is there even without ua_min/max
        assert i18n_setup.t("amp.drive_line", half="4.0", vpp="8.0") in html
