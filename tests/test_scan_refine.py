"""Tests for adaptive refine: down-sweep, grid helpers, interval detection, and integration."""

from unittest.mock import MagicMock, patch

import pytest

from tests.scan_test_helpers import (
    _HEATER, _make_mock_client, _get_param_default, _otherwise, _tester_with, _told,
    CalibrationData, ScanSettings, ScanRange,
    _build_down_sweep_ua, _closest_grid_idx,
    _build_refine_ua, _refine_curve_inline,
    run_scan,
)
from lm19.scan.refine import _analyse_curve_intervals
from tests._fake_device import wire_get_ia_real
from lm19.scan.events import SCAN_EVENT_REFINE_COUNT


class TestBuildDownSweepUa:
    """Test _build_down_sweep_ua: soft bisection for coarse grids."""

    def _ua_list(self, result):
        """Extract Ua values from (ua, is_grid) tuples."""
        return [ua for ua, _ in result]

    def _grid_only(self, result):
        """Extract only grid-marked Ua values."""
        return [ua for ua, g in result if g]

    def _intermed_only(self, result):
        """Extract only intermediate (non-grid) Ua values."""
        return [ua for ua, g in result if not g]

    def test_no_bisection_small_step(self):
        """Step 10V < max_step 25V → no intermediate points, all grid."""
        grid_desc = [190, 180, 170, 160]
        result = _build_down_sweep_ua(grid_desc, 200.0, 25.0)
        assert self._ua_list(result) == [190, 180, 170, 160]
        assert all(g for _, g in result)

    def test_bisection_50v_step(self):
        """Step 50V > max_step 25V → bisect; intermediates marked non-grid."""
        grid_desc = [150, 100, 50]
        result = _build_down_sweep_ua(grid_desc, 200.0, 25.0)
        ua_vals = self._ua_list(result)
        assert 175.0 in ua_vals
        assert 150.0 in ua_vals
        assert 125.0 in ua_vals
        assert 100.0 in ua_vals
        assert ua_vals[-1] == 50
        for i in range(1, len(ua_vals)):
            assert ua_vals[i - 1] > ua_vals[i], "Must be descending"
        assert self._grid_only(result) == [150, 100, 50]
        assert len(self._intermed_only(result)) > 0

    def test_bisection_100v_step(self):
        """Step 100V → split into 4 parts; only last is grid."""
        grid_desc = [100]
        result = _build_down_sweep_ua(grid_desc, 200.0, 25.0)
        assert len(result) == 4
        assert result[0][0] == pytest.approx(175.0, abs=0.5)
        assert result[-1][0] == pytest.approx(100.0, abs=0.5)
        assert result[-1][1]
        assert not result[0][1]

    def test_disabled_zero_max(self):
        """max_step=0 → no bisection, all grid."""
        grid_desc = [100, 0]
        result = _build_down_sweep_ua(grid_desc, 200.0, 0)
        assert self._ua_list(result) == [100, 0]
        assert all(g for _, g in result)

    def test_exact_max_step_no_bisection(self):
        """Step exactly equals max_step → no bisection."""
        grid_desc = [175]
        result = _build_down_sweep_ua(grid_desc, 200.0, 25.0)
        assert self._ua_list(result) == [175]
        assert result[0][1]

    def test_mixed_steps(self):
        """First step large (50V), rest normal (10V)."""
        grid_desc = [150, 140, 130]
        result = _build_down_sweep_ua(grid_desc, 200.0, 25.0)
        ua_vals = self._ua_list(result)
        assert 175.0 in ua_vals
        assert 150.0 in ua_vals
        assert 140.0 in ua_vals
        assert 130.0 in ua_vals
        assert ua_vals[-1] == 130
        assert self._grid_only(result) == [150, 140, 130]

    def test_empty_grid(self):
        result = _build_down_sweep_ua([], 200.0, 25.0)
        assert result == []


# ======================================================================
# Adaptive refine — analysis & grid construction
# ======================================================================

class TestClosestGridIdx:
    def test_exact_match(self):
        assert _closest_grid_idx(50, [0, 50, 100]) == 1

    def test_between(self):
        assert _closest_grid_idx(47, [0, 50, 100]) == 1

    def test_at_start(self):
        assert _closest_grid_idx(2, [0, 50, 100]) == 0

    def test_at_end(self):
        assert _closest_grid_idx(99, [0, 50, 100]) == 2


_OUT_OF_REACH = 100.0   # a threshold no curve here comes near


def _refine_settings(**kw) -> ScanSettings:
    """A scan with refinement on: one bisection, the thresholds given."""
    defaults = dict(
        ua=ScanRange(0, 100, 10), ug1=ScanRange(0, 0, 0),
        ug2=ScanRange(250, 250, 0), uh=6.3, ih=0.0,
        refine_enabled=True, refine_max_depth=1, refine_min_step_ua=3.0,
        refine_onset_ma=0.5, refine_curvature_thr=0.15,
        refine_gradient_ratio=3.0, refine_ig2_delta_min=0.5,
        refine_delta_ia_thr=0.25,
    )
    defaults.update(kw)
    return ScanSettings(**defaults)


def _curve(ua_values, ia_values):
    return [{"ua": ua, "ug1": 0.0, "ia": ia} for ua, ia in zip(ua_values, ia_values)]


def _marked(points, ua_values, *, onset=_OUT_OF_REACH, curvature=_OUT_OF_REACH,
            gradient=_OUT_OF_REACH, jump=_OUT_OF_REACH) -> set:
    """The grid intervals the analysis of one coarse curve marks, with only
    the criteria given in reach (the screen kink is a pentode sweep's,
    below)."""
    return _analyse_curve_intervals(
        points, ua_values, onset, curvature, gradient, _OUT_OF_REACH, jump,
        False)


class TestTheIntervalsOneCurveMarks:
    """What the analysis of one coarse curve marks for refinement, each
    criterion with the others out of reach: refinement goes where the
    criterion fires, and stays near it."""

    def test_a_flat_curve_marks_nothing(self) -> None:
        ua_values = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
        flat = _curve(ua_values, [5.0] * len(ua_values))
        assert _marked(flat, ua_values, onset=0.5, curvature=0.15,
                       gradient=3.0, jump=0.25) == set()

    def test_a_curve_of_one_point_marks_nothing(self) -> None:
        assert _marked(_curve([0], [5.0]), [0, 10, 20], onset=0.5,
                       curvature=0.15, gradient=3.0, jump=0.25) == set()

    def test_where_the_current_starts(self) -> None:
        ua_values = [0, 10, 20, 30, 40]
        marked = _marked(_curve(ua_values, [0.0, 0.0, 0.1, 2.0, 5.0]),
                         ua_values, onset=0.5)
        assert 2 in marked and 0 not in marked

    def test_where_the_curve_bends(self) -> None:
        """The knee of a pentode at 30 V."""
        ua_values = [0, 10, 20, 30, 40, 50, 60]
        marked = _marked(_curve(ua_values, [0.0, 0.5, 1.0, 8.0, 9.0, 9.5, 10.0]),
                         ua_values, curvature=0.15)
        assert {2, 3} <= marked and 5 not in marked

    def test_where_the_slope_changes(self) -> None:
        ua_values = [0, 10, 20, 30, 40, 50, 60]
        marked = _marked(_curve(ua_values, [0.0, 0.1, 0.2, 5.0, 6.0, 7.0, 8.0]),
                         ua_values, gradient=3.0)
        assert {1, 2} <= marked and 5 not in marked

    def test_where_the_current_jumps(self) -> None:
        ua_values = [0, 10, 20, 30, 40]
        marked = _marked(_curve(ua_values, [0.0, 1.0, 2.0, 10.0, 10.0]),
                         ua_values, jump=0.25)
        assert 2 in marked and 0 not in marked


class TestAKinkOfTheScreenCurrent:
    """A kink of the screen current is refined only where the screen is
    on its own supply: a triode has no screen current to read, and a screen
    that follows the anode has no kink of its own. The refinement after a
    curve decides which sweep it is in."""

    _UA = [0, 10, 20, 30, 40]
    _IA = [5.0, 5.5, 4.0, 6.0, 6.5]
    _IG2 = [10.0, 8.0, 12.0, 5.0, 3.0]

    def _refined(self, **mode) -> list:
        """The anode voltages the refinement after the curve goes to; every
        criterion but the screen kink out of reach."""
        settings = _refine_settings(
            refine_onset_ma=_OUT_OF_REACH, refine_curvature_thr=_OUT_OF_REACH,
            refine_gradient_ratio=_OUT_OF_REACH,
            refine_delta_ia_thr=_OUT_OF_REACH, refine_ig2_delta_min=0.5,
            **mode)
        curve = [{"ua": ua, "ug1": 0.0, "ia": ia, "ig2": ig2, "ug2": 250.0}
                 for ua, ia, ig2 in zip(self._UA, self._IA, self._IG2)]
        settled = []

        def read_point():
            return {"ua": settled[-1], "ug1": 0.0, "ia": 5.0, "ig2": 6.0,
                    "ug2": 250.0}

        _refine_curve_inline(curve, self._UA, settings, settled.append,
                             lambda _ug2: None, read_point, None, None, 0.0, 0.0)
        return settled

    def test_a_screen_on_its_own_supply(self) -> None:
        assert self._refined() == [5.0, 15.0, 25.0, 35.0]

    @pytest.mark.parametrize("mode", [{"is_triode": True}, {"ug2_track_ua": True}],
                             ids=["a triode", "a screen that follows the anode"])
    def test_no_other(self, mode) -> None:
        assert self._refined(**mode) == []


class TestBuildRefineUa:
    """Tests for _build_refine_ua — recursive bisection."""

    def test_single_bisection(self):
        ua = [0, 10, 20, 30, 40]
        result = _build_refine_ua(ua, {2}, min_step=3.0, max_depth=1)
        assert result == [25]

    def test_double_bisection(self):
        ua = [0, 20, 40, 60]
        result = _build_refine_ua(ua, {1}, min_step=3.0, max_depth=2)
        assert result == [25, 30, 35]

    def test_min_step_stops_bisection(self):
        ua = [0, 10, 20]
        result = _build_refine_ua(ua, {1}, min_step=4.0, max_depth=3)
        assert result == [15]

    def test_min_step_prevents_any_bisection(self):
        ua = [0, 5, 10]
        result = _build_refine_ua(ua, {1}, min_step=3.0, max_depth=2)
        assert result == []

    def test_rounding_prevents_duplicate(self):
        ua = [0, 1, 2]
        result = _build_refine_ua(ua, {0}, min_step=0.1, max_depth=1)
        assert result == []

    def test_multiple_intervals(self):
        ua = [0, 10, 20, 30, 40, 50]
        result = _build_refine_ua(ua, {1, 3}, min_step=3.0, max_depth=1)
        assert result == [15, 35]

    def test_empty_intervals(self):
        assert _build_refine_ua([0, 10], set(), 3.0, 2) == []

    def test_max_depth_zero(self):
        assert _build_refine_ua([0, 10], {0}, 1.0, 0) == []


@pytest.mark.usefixtures("no_waiting")
class TestRunScanRefine:
    """Integration tests: refine pass in run_scan."""

    def _make_settings(self, **kwargs):
        defaults = dict(
            ua=ScanRange(0, 100, 20),   # [0, 20, 40, 60, 80, 100]
            ug1=ScanRange(0, 0, 0),
            ug2=ScanRange(250, 250, 0),
            uh=6.3, ih=0.0,
            is_triode=False,
            ua_settle_per_volt_s=0.0, ua_settle_base_s=0.0,
            ua_tolerance=1.0, ua_retries=1,
            ug1_settle_per_volt_s=0.0, ug1_settle_base_s=0.0,
            ug1_tolerance=0.1, ug1_retries=1,
            ug2_settle_per_volt_s=0.0, ug2_settle_base_s=0.0,
            ug2_tolerance=1.0, ug2_retries=1,
            ia_samples=1, calibration=CalibrationData(),
        )
        defaults.update(kwargs)
        return ScanSettings(**defaults)

    def test_refine_disabled_no_extra(self):
        """refine_enabled=False → only coarse points."""
        client = _make_mock_client()
        client.get_param.side_effect = _get_param_default(100)
        settings = self._make_settings(refine_enabled=False)
        points = run_scan(client, settings)
        assert len(points) == 6

    def test_refine_pentode_adds_points(self):
        """Pentode scan with refine: knee triggers extra midpoints."""
        client = _make_mock_client()

        def get_param_side(name, real=False):
            last_ua = 0
            if client.set_param.called:
                for c in reversed(client.set_param.call_args_list):
                    if c[0][0] == "Ua":
                        last_ua = c[0][1]
                        break
            if name == "Ia" and real:
                if last_ua <= 20:
                    return 50
                elif last_ua <= 40:
                    return 5000
                else:
                    return 5500
            if name == "Ua" and real:
                return last_ua
            if name == "Ug2" and real:
                if client.set_param.called:
                    for c in reversed(client.set_param.call_args_list):
                        if c[0][0] == "Ug2":
                            return c[0][1]
                return 250
            return _otherwise(client, name)

        client.get_param.side_effect = get_param_side
        settings = self._make_settings(
            refine_enabled=True,
            refine_max_depth=1,
            refine_min_step_ua=3.0,
            refine_onset_ma=0.5,
            refine_curvature_thr=0.15,
            refine_gradient_ratio=3.0,
            refine_ig2_delta_min=0.5,
            refine_delta_ia_thr=0.25,
        )
        points = run_scan(client, settings)
        assert len(points) > 6
        ua_list = [p["ua"] for p in points]
        assert len(ua_list) == len(set(ua_list))

    def test_refine_triode_mode(self):
        """Triode scan with refine works (single Ug2 group)."""
        client = _make_mock_client()

        def get_param_side(name, real=False):
            last_ua = 0
            if client.set_param.called:
                for c in reversed(client.set_param.call_args_list):
                    if c[0][0] == "Ua":
                        last_ua = c[0][1]
                        break
            if name == "Ia" and real:
                return 0 if last_ua < 40 else 3000
            if name == "Ua" and real:
                return last_ua
            return _HEATER.get(name, 0)

        client.get_param.side_effect = get_param_side
        settings = self._make_settings(
            is_triode=True,
            refine_enabled=True,
            refine_max_depth=1,
            refine_min_step_ua=3.0,
        )
        points = run_scan(client, settings)
        assert len(points) > 6

    def test_refine_track_per_ug1_not_full_range(self):
        """Each curve of a triode-connected tube is refined where its own
        current starts — 20 V of the anode further for every volt of the
        grid — and not where that of another curve does."""
        starts_at = {-4.0: 100.0, -2.0: 60.0, 0.0: 20.0}
        client = _tester_with(lambda ua, ug1, _ug2: (
            50.0 if ua >= 20.0 - 20.0 * ug1 else 0.0, 0.0))
        settings = self._make_settings(
            ua=ScanRange(0, 120, 20),
            ug1=ScanRange(-4, 0, 2),
            ug2=ScanRange(0, 0, 0),
            ug2_track_ua=True,
            ug2_offset=0.0,
            refine_enabled=True,
            refine_max_depth=1,
            refine_min_step_ua=3.0,
        )
        points = run_scan(client, settings)
        assert {p["ug1"] for p in points} == set(starts_at)
        for ug1, start in starts_at.items():
            refined = [p["ua"] for p in points if p["ug1"] == ug1 and p["ua"] % 20]
            # the interval the current starts in, and no more than two on
            # either side of it: the whole grid would be 10 to 110 V
            assert start - 10.0 in refined, (ug1, refined)
            assert max(abs(ua - start) for ua in refined) <= 50.0, (ug1, refined)

    def test_refine_flat_no_extra(self):
        """Completely flat curve → no refine intervals → no extra points."""
        client = _make_mock_client()
        client.get_param.side_effect = _get_param_default(500)
        settings = self._make_settings(refine_enabled=True, refine_max_depth=2)
        points = run_scan(client, settings)
        assert len(points) == 6

    def test_refine_sorted_output(self):
        """After refine, points are sorted by (ug2, ug1, ua)."""
        client = _make_mock_client()

        def get_param_side(name, real=False):
            last_ua = 0
            if client.set_param.called:
                for c in reversed(client.set_param.call_args_list):
                    if c[0][0] == "Ua":
                        last_ua = c[0][1]
                        break
            if name == "Ia" and real:
                return 0 if last_ua < 40 else 5000
            if name == "Ua" and real:
                return last_ua
            if name == "Ug2" and real:
                if client.set_param.called:
                    for c in reversed(client.set_param.call_args_list):
                        if c[0][0] == "Ug2":
                            return c[0][1]
                return 250
            return _otherwise(client, name)

        client.get_param.side_effect = get_param_side
        settings = self._make_settings(
            refine_enabled=True, refine_max_depth=1, refine_min_step_ua=3.0)
        points = run_scan(client, settings)
        assert len(points) > 6
        ua_list = [p["ua"] for p in points]
        assert ua_list == sorted(ua_list)

    def test_refine_respects_pg2_boundary(self):
        """The screen is over its limit below 40 V, and the way down ends
        there. The current rises right below that point, so the refinement is
        asked for on both sides of it: it fills in above, and the anode is
        not sent below."""
        client = _make_mock_client()

        def get_param_side(name, real=False):
            last_ua = 0
            if client.set_param.called:
                for c in reversed(client.set_param.call_args_list):
                    if c[0][0] == "Ua":
                        last_ua = c[0][1]
                        break
            if name == "Ig2" and real:
                return 2000 if last_ua < 40 else 100
            if name == "Ia" and real:
                if last_ua < 40:
                    return 10
                elif last_ua <= 60:
                    return 5000
                else:
                    return 5500
            if name == "Ua" and real:
                return last_ua
            if name == "Ug2" and real:
                if client.set_param.called:
                    for c in reversed(client.set_param.call_args_list):
                        if c[0][0] == "Ug2":
                            return c[0][1]
                return 250
            return _otherwise(client, name)

        client.get_param.side_effect = get_param_side
        settings = self._make_settings(
            ua=ScanRange(0, 100, 20),
            ug1=ScanRange(0, 0, 0),
            ug2=ScanRange(250, 250, 0),
            pig2_max_w=2.5,
            pig2_over_pct=20.0,
            refine_enabled=True,
            refine_max_depth=1,
            refine_min_step_ua=3.0,
            refine_onset_ma=0.5,
            refine_curvature_thr=0.15,
            refine_gradient_ratio=3.0,
            refine_ig2_delta_min=0.5,
            refine_delta_ia_thr=0.25,
        )
        points = run_scan(client, settings)
        assert [p["ua"] for p in points] == [40, 50, 60, 70, 80, 90, 100]
        # (the walk down turned back between 30 and 40 V)
        assert 30 not in _told(client, "Ua")

    def test_refine_track_mode_pg2_skip(self):
        """Track mode refine: Pg2-exceeding points skipped via continue."""
        client = _make_mock_client()

        def get_param_side(name, real=False):
            last_ua = 0
            if client.set_param.called:
                for c in reversed(client.set_param.call_args_list):
                    if c[0][0] == "Ua":
                        last_ua = c[0][1]
                        break
            if name == "Ia" and real:
                return 0 if last_ua < 30 else 3000
            if name == "Ig2" and real:
                if 25 <= last_ua <= 35:
                    return 1500
                return 50
            if name == "Ua" and real:
                return last_ua
            if name == "Ug2" and real:
                if client.set_param.called:
                    for c in reversed(client.set_param.call_args_list):
                        if c[0][0] == "Ug2":
                            return c[0][1]
                return 200
            return _otherwise(client, name)

        client.get_param.side_effect = get_param_side
        settings = self._make_settings(
            ua=ScanRange(0, 100, 20),
            ug2_track_ua=True,
            ug2_offset=200.0,
            pig2_max_w=2.5,
            pig2_over_pct=20.0,
            refine_enabled=True,
            refine_max_depth=1,
            refine_min_step_ua=3.0,
        )
        points = run_scan(client, settings)
        assert points, "the scan measured nothing"
        commanded = {c[0][1] for c in client.set_param.call_args_list
                     if c[0][0] == "Ua"}
        between = {ua for ua in commanded if 20 < ua < 40}
        assert between, "the refinement never went between 20 and 40 V"
        kept = {p["ua"] for p in points}
        assert not kept & between, "a point over the Pg2 limit was kept"
        for p in points:
            pg2_w = p["ug2"] * p["ig2"] / 1000.0
            assert pg2_w <= 3.0, f"Ua={p['ua']}"

    def test_refine_pentode_multiple_ug2_respects_pg2(self):
        """A point the refinement puts between two good ones is judged as
        they are, by the power of the screen at the voltage it was read at.

        A tetrode: about 30 V its anode sheds its current to the screen,
        which takes 8.7 mA there at 200 V and 16 mA at 300 V: 1.7 and 4.8 W
        of 3.5. Both are under the limit of the current, and 16 mA at the
        200 V of the first level would be under that of the power as well."""
        def currents(ua, ug1, ug2):
            cathode = 0.316 * max(0.0, ug1 + ug2 / 20.0) ** 1.5
            share = (1.0 - 0.04 * ua if ua < 20 else 0.2 if ua < 25
                     else 0.87 if ua <= 35 else 0.055)
            return cathode * (1.0 - share), cathode * share

        client = _tester_with(currents)
        settings = self._make_settings(
            ua=ScanRange(20, 100, 20),
            ug1=ScanRange(0, 0, 0),
            ug2=ScanRange(200, 300, 100),
            pig2_max_w=3.5,
            pig2_over_pct=0.0,
            ig2_max_ma=20.0,
            refine_enabled=True,
            refine_max_depth=1,
            refine_min_step_ua=3.0,
        )
        points = run_scan(client, settings)
        read = {level: [p["ua"] for p in points if p["ug2"] == level] for level in (200, 300)}
        assert _told(client, "Ua").count(30) == 2, "the refinement went there at both levels"
        assert read == {200: [20, 30, 40, 50, 60, 70, 80, 100],
                        300: [20, 40, 50, 60, 70, 80, 100]}

    def test_refine_pa_limit_breaks_refine_loop(self):
        """Pa limit should break the refine inner loop just like the coarse pass."""
        client = _make_mock_client()

        def get_param_side(name, real=False):
            last_ua = 0
            if client.set_param.called:
                for c in reversed(client.set_param.call_args_list):
                    if c[0][0] == "Ua":
                        last_ua = c[0][1]
                        break
            if name == "Ia" and real:
                if last_ua < 40:
                    return 0
                elif last_ua < 50:
                    return 3000
                else:
                    return 50000
            if name == "Ua" and real:
                return last_ua
            if name == "Ug2" and real:
                if client.set_param.called:
                    for c in reversed(client.set_param.call_args_list):
                        if c[0][0] == "Ug2":
                            return c[0][1]
                return 250
            return _otherwise(client, name)

        client.get_param.side_effect = get_param_side
        settings = self._make_settings(
            ua=ScanRange(0, 100, 20),
            ug1=ScanRange(0, 0, 0),
            ug2=ScanRange(250, 250, 0),
            pa_max_w=3.0,
            pa_over_pct=20.0,
            refine_enabled=True,
            refine_max_depth=1,
            refine_min_step_ua=3.0,
        )
        points = run_scan(client, settings)
        # Pa crosses its limit between 40 V (1.2 W) and 60 V (30 W): the
        # coarse pass and the refinement both end there, and a point the
        # refinement adds (off the 20 V grid) is under the limit
        assert points, "the scan measured nothing"
        top = max(p["ua"] for p in points)
        assert top >= 40
        assert top <= 60, f"points measured past the Pa break: {top} V"
        refined = [p for p in points if p["ua"] % 20]
        assert refined, "the refinement added nothing"
        limit_w = 3.0 * (1 + 20.0 / 100)
        assert [p["ua"] for p in refined if p["ua"] * p["ia"] / 1000.0 > limit_w] == []

    def test_refine_pg2_all_unsafe_no_crash(self):
        """When entire sweep is Pg2-unsafe, refine should not crash (IndexError)."""
        client = _make_mock_client()
        _state = {}

        def capture_set(name, value, delay=0.05):
            _state[name] = value

        client.set_param = MagicMock(side_effect=capture_set)

        def get_param_side(name, real=False):
            if name == "Ig2" and real:
                return 5000
            if name == "Ia" and real:
                return _otherwise(client, name)
            if name == "Ug2" and real:
                return 250
            return _HEATER.get(name, _state.get(name, 0))

        client.get_param.side_effect = get_param_side
        settings = self._make_settings(
            ua=ScanRange(0, 100, 20),
            ug1=ScanRange(0, 0, 0),
            ug2=ScanRange(250, 250, 0),
            pig2_max_w=0.5,
            pig2_over_pct=20.0,
            refine_enabled=True,
            refine_max_depth=1,
            refine_min_step_ua=3.0,
        )
        points = run_scan(client, settings)
        assert len(points) == 0


@pytest.mark.usefixtures("no_waiting")
class TestRefineCountEvent:
    """Verify that inline refine emits refine_count events via progress."""

    def _make_settings(self, **kwargs):
        defaults = dict(
            ua=ScanRange(0, 100, 20),
            ug1=ScanRange(0, 0, 0),
            ug2=ScanRange(250, 250, 0),
            uh=6.3, ih=0.0,
            is_triode=False,
            ua_settle_per_volt_s=0.0, ua_settle_base_s=0.0,
            ua_tolerance=1.0, ua_retries=1,
            ug1_settle_per_volt_s=0.0, ug1_settle_base_s=0.0,
            ug1_tolerance=0.1, ug1_retries=1,
            ug2_settle_per_volt_s=0.0, ug2_settle_base_s=0.0,
            ug2_tolerance=1.0, ug2_retries=1,
            ia_samples=1, calibration=CalibrationData(),
        )
        defaults.update(kwargs)
        return ScanSettings(**defaults)

    def test_refine_count_event_emitted(self):
        """When refine adds points, a refine_count event with positive count is emitted."""
        client = _make_mock_client()

        def get_param_side(name, real=False):
            last_ua = 0
            if client.set_param.called:
                for c in reversed(client.set_param.call_args_list):
                    if c[0][0] == "Ua":
                        last_ua = c[0][1]
                        break
            if name == "Ia" and real:
                return 0 if last_ua < 40 else 5000
            if name == "Ua" and real:
                return last_ua
            if name == "Ug2" and real:
                if client.set_param.called:
                    for c in reversed(client.set_param.call_args_list):
                        if c[0][0] == "Ug2":
                            return c[0][1]
                return 250
            return _otherwise(client, name)

        client.get_param.side_effect = get_param_side
        events = []
        settings = self._make_settings(
            refine_enabled=True, refine_max_depth=1, refine_min_step_ua=3.0)
        run_scan(client, settings, progress=lambda e: events.append(e))
        refine_events = [e for e in events if isinstance(e, dict)
                         and e.get("event") == SCAN_EVENT_REFINE_COUNT]
        assert len(refine_events) > 0, "At least one refine_count event expected"
        for ev in refine_events:
            assert "count" in ev
            assert ev["count"] > 0

    def test_no_refine_count_when_disabled(self):
        """With refine_enabled=False, no refine_count events are emitted."""
        client = _make_mock_client()
        client.get_param.side_effect = _get_param_default(100)
        events = []
        settings = self._make_settings(refine_enabled=False)
        run_scan(client, settings, progress=lambda e: events.append(e))
        refine_events = [e for e in events if isinstance(e, dict)
                         and e.get("event") == SCAN_EVENT_REFINE_COUNT]
        assert len(refine_events) == 0

    def test_refine_count_sum_matches_extra_points(self):
        """Sum of all refine_count values should equal the number of extra points."""
        client = _make_mock_client()

        def get_param_side(name, real=False):
            last_ua = 0
            if client.set_param.called:
                for c in reversed(client.set_param.call_args_list):
                    if c[0][0] == "Ua":
                        last_ua = c[0][1]
                        break
            if name == "Ia" and real:
                return 0 if last_ua < 40 else 5000
            if name == "Ua" and real:
                return last_ua
            if name == "Ug2" and real:
                if client.set_param.called:
                    for c in reversed(client.set_param.call_args_list):
                        if c[0][0] == "Ug2":
                            return c[0][1]
                return 250
            return _otherwise(client, name)

        client.get_param.side_effect = get_param_side
        events = []
        settings = self._make_settings(
            refine_enabled=True, refine_max_depth=1, refine_min_step_ua=3.0)
        points = run_scan(client, settings, progress=lambda e: events.append(e))
        refine_total = sum(e["count"] for e in events
                          if isinstance(e, dict) and e.get("event") == SCAN_EVENT_REFINE_COUNT)
        coarse_count = 6
        extra_points = len(points) - coarse_count
        assert refine_total == extra_points, (
            f"refine_count sum ({refine_total}) != extra points ({extra_points})")


class TestRefineCurveInlineUnit:
    """Unit tests for _refine_curve_inline helper."""

    def _settings(self, **kw):
        defaults = dict(
            ua=ScanRange(0, 100, 20), ug1=ScanRange(0, 0, 0),
            ug2=ScanRange(250, 250, 0), uh=6.3, ih=0.0,
            is_triode=True,
            refine_enabled=True, refine_max_depth=1,
            refine_min_step_ua=3.0, refine_onset_ma=0.5,
            refine_curvature_thr=0.15, refine_gradient_ratio=3.0,
            refine_ig2_delta_min=0.5, refine_delta_ia_thr=0.25,
        )
        defaults.update(kw)
        return ScanSettings(**defaults)

    def _mock_read(self, ua_to_ia):
        """Return a read_point function that produces points based on Ua→Ia map."""
        self._last_ua = 0.0

        def settle_ua(ua):
            self._last_ua = ua
            return ua

        def read_point():
            ua = self._last_ua
            ia = ua_to_ia.get(ua, 0.0)
            return {"ua": ua, "ug1": 0.0, "ug2": 250.0, "ia": ia,
                    "ig2": 0.0, "uh": 6.3, "ih": 0.3}

        return settle_ua, read_point

    def test_refine_disabled_returns_empty(self):
        s = self._settings(refine_enabled=False)
        ua_vals = [0, 20, 40, 60, 80, 100]
        pts = [{"ua": u, "ug1": 0.0, "ia": 0 if u < 40 else 50.0, "ig2": 0.0}
               for u in ua_vals]
        settle_ua, read_point = self._mock_read({})
        result = _refine_curve_inline(pts, ua_vals, s, settle_ua, None,
                                      read_point, None, None, 0.0, 0.0)
        assert result == []

    def test_too_few_points_returns_empty(self):
        s = self._settings()
        ua_vals = [0, 20, 40, 60, 80, 100]
        pts = [{"ua": 0, "ug1": 0.0, "ia": 0.0, "ig2": 0.0},
               {"ua": 20, "ug1": 0.0, "ia": 5.0, "ig2": 0.0}]
        settle_ua, read_point = self._mock_read({})
        result = _refine_curve_inline(pts, ua_vals, s, settle_ua, None,
                                      read_point, None, None, 0.0, 0.0)
        assert result == []

    def test_flat_curve_returns_empty(self):
        s = self._settings()
        ua_vals = [0, 20, 40, 60, 80, 100]
        pts = [{"ua": u, "ug1": 0.0, "ia": 5.0, "ig2": 0.5} for u in ua_vals]
        settle_ua, read_point = self._mock_read({})
        result = _refine_curve_inline(pts, ua_vals, s, settle_ua, None,
                                      read_point, None, None, 0.0, 0.0)
        assert result == []

    def test_onset_triggers_refine(self):
        """Curve with onset at Ua~40 should produce refine midpoints."""
        s = self._settings()
        ua_vals = [0, 20, 40, 60, 80, 100]
        pts = [
            {"ua": 0, "ug1": 0.0, "ia": 0.0, "ig2": 0.0},
            {"ua": 20, "ug1": 0.0, "ia": 0.0, "ig2": 0.0},
            {"ua": 40, "ug1": 0.0, "ia": 50.0, "ig2": 0.0},
            {"ua": 60, "ug1": 0.0, "ia": 55.0, "ig2": 0.0},
            {"ua": 80, "ug1": 0.0, "ia": 57.0, "ig2": 0.0},
            {"ua": 100, "ug1": 0.0, "ia": 58.0, "ig2": 0.0},
        ]
        ua_to_ia = {30: 25.0, 10: 0.0, 50: 52.0}
        settle_ua, read_point = self._mock_read(ua_to_ia)
        events = []
        result = _refine_curve_inline(pts, ua_vals, s, settle_ua, None,
                                      read_point, lambda e: events.append(e),
                                      None, 0.0, 0.0)
        assert len(result) > 0
        refine_ua_values = [p["ua"] for p in result]
        for ua in refine_ua_values:
            assert ua not in ua_vals, "Refine should not duplicate grid points"
        refine_events = [e for e in events if isinstance(e, dict)
                         and e.get("event") == SCAN_EVENT_REFINE_COUNT]
        assert len(refine_events) == 1
        assert refine_events[0]["count"] == len(result)

    def test_it_stays_between_the_points_the_curve_has(self):
        """What lies below the lowest of them is what the curve was ended at:
        a screen over its limit, an anode voltage that was never taken."""
        s = self._settings()
        ua_vals = [0, 20, 40, 60, 80, 100]
        currents = {0: 0.0, 20: 0.0, 40: 50.0, 60: 55.0, 80: 57.0, 100: 58.0}
        settle_ua, read_point = self._mock_read({30: 25.0, 10: 0.0, 50: 52.0})

        def refined(lowest):
            points = [{"ua": ua, "ug1": 0.0, "ia": ia, "ig2": 0.0}
                      for ua, ia in currents.items() if ua >= lowest]
            return [p["ua"] for p in _refine_curve_inline(
                points, ua_vals, s, settle_ua, None, read_point, None, None,
                0.0, 0.0)]

        assert refined(0) == [10.0, 30.0, 50.0, 70.0]
        assert refined(40) and min(refined(40)) > 40.0

    def test_stop_aborts_refine(self):
        """Stop callback should abort refine early."""
        s = self._settings()
        ua_vals = [0, 20, 40, 60, 80, 100]
        pts = [
            {"ua": 0, "ug1": 0.0, "ia": 0.0, "ig2": 0.0},
            {"ua": 20, "ug1": 0.0, "ia": 0.0, "ig2": 0.0},
            {"ua": 40, "ug1": 0.0, "ia": 50.0, "ig2": 0.0},
            {"ua": 60, "ug1": 0.0, "ia": 55.0, "ig2": 0.0},
            {"ua": 80, "ug1": 0.0, "ia": 57.0, "ig2": 0.0},
            {"ua": 100, "ug1": 0.0, "ia": 58.0, "ig2": 0.0},
        ]
        ua_to_ia = {30: 25.0, 10: 0.0, 50: 52.0}
        settle_ua, read_point = self._mock_read(ua_to_ia)
        result = _refine_curve_inline(pts, ua_vals, s, settle_ua, None,
                                      read_point, None, lambda: True,
                                      0.0, 0.0)
        assert result == []

    # -- refinement stays between the points the curve has measured ----

    # A curve whose current climbs steeply to its end at 60 V, on a grid
    # that goes on to 100 V: the curve was ended there, short of a limit.
    _ENDED_AT_60 = [
        {"ua": 0, "ug1": 0.0, "ia": 0.0, "ig2": 0.0},
        {"ua": 20, "ug1": 0.0, "ia": 0.0, "ig2": 0.0},
        {"ua": 40, "ug1": 0.0, "ia": 10.0, "ig2": 0.0},
        {"ua": 60, "ug1": 0.0, "ia": 60.0, "ig2": 0.0},
    ]

    def _commanded(self, pts, ua_vals, **more):
        """The anode voltages a refinement of ``pts`` commands."""
        commanded = []
        settle_ua, read_point = self._mock_read({})

        def settle(ua):
            commanded.append(ua)
            return settle_ua(ua)

        limits = dict(pa_limit=0.0, pg2_limit=0.0)
        limits.update(more)
        _refine_curve_inline(pts, ua_vals, self._settings(), settle, None,
                             read_point, None, None, **limits)
        return commanded

    def test_nothing_is_refined_past_the_last_point_of_the_curve(self):
        """The analysis marks whole intervals of the grid, the one past
        the end of the curve among them. A curve ended short of a limit
        has the limit in that interval: no point is put there."""
        commanded = self._commanded(self._ENDED_AT_60,
                                    [0, 20, 40, 60, 80, 100])
        assert commanded, "the curve was not refined at all"
        assert max(commanded) < 60
        # its steep part is still refined, on both sides of the knee
        assert 50.0 in commanded
        assert 30.0 in commanded

    def test_nothing_is_refined_below_the_first_point_of_the_curve(self):
        """A curve entered above the foot of the grid — a pentode's, that
        the screen keeps out of the low anode voltages."""
        pts = [dict(p, ua=p["ua"] + 40) for p in self._ENDED_AT_60]
        commanded = self._commanded(pts, [0, 20, 40, 60, 80, 100, 120])
        assert commanded
        assert min(commanded) > 40
        assert max(commanded) < 100

    def test_a_point_over_the_anode_limit_is_not_refined_towards(self):
        """The last point of a curve may be one a measured check found
        over the limit. Between it and the point before it the tube is
        over the limit somewhere: the refinement ends at the last point
        UNDER the limit."""
        pa_limit = 2.0      # 60 V x 60 mA = 3.6 W is over, 40 V x 10 mA not
        commanded = self._commanded(self._ENDED_AT_60,
                                    [0, 20, 40, 60, 80, 100],
                                    pa_limit=pa_limit)
        assert commanded
        assert max(commanded) < 40

    def test_a_curve_with_one_point_under_the_limit_is_not_refined(self):
        pts = [dict(p) for p in self._ENDED_AT_60]
        for p in pts[1:]:
            p["ia"] = 500.0
        assert self._commanded(pts, [0, 20, 40, 60, 80, 100], pa_limit=1.0) == []

    def test_a_curve_with_no_point_under_the_limit_is_not_refined(self):
        """Every point of it over the limit — a curve the measured check
        ended at once: there is no span to refine in, and nothing to
        take the ends of."""
        # the same steep shape, lifted so that every point is over
        pts = [dict(p, ua=p["ua"] + 20, ia=p["ia"] + 100.0)
               for p in self._ENDED_AT_60]
        grid = [0, 20, 40, 60, 80, 100]
        assert self._commanded(pts, grid), "with no limit this curve is refined"
        assert self._commanded(pts, grid, pa_limit=1.0) == []


# ---------------------------------------------------------------------------
# Refine efficiency regression: point count stays within reasonable bounds
# ---------------------------------------------------------------------------

class TestRefineEfficiencyRegression:
    """Weak regression guard for adaptive refinement.

    Uses synthetic pentode with sharp knee at Ua≈Ug2 to trigger refine.
    Asserts:
      - refine adds points vs plain grid (not broken / no-op)
      - refine count stays within 3× grid (not runaway)

    Thresholds intentionally loose — this is not a tuning test, just a
    regression guard against major refine breakage.  For tuning see
    ``tools/refine_efficiency.py``.
    """

    def _make_tube_client(self):
        """Mock client: synthetic pentode Ia(Ua, Ug1, Ug2) with soft knee."""
        import numpy as np
        client = MagicMock()
        state = {"Ua": 0.0, "Ug1": 0.0, "Ug2": 0.0}

        def cap_set(name, value, delay=0.05):
            state[name] = float(value)

        def get_s(name, real=False):
            if name == "Er":
                return 0
            if name in ("Ua", "Ug2") and real:
                return state.get(name, 0)
            if name == "Ug1" and real:
                return state.get("Ug1", 0)
            if name == "Ia" and real:
                ug1 = -state.get("Ug1", 0) / 100.0
                ug2 = state.get("Ug2", 0)
                ua = state.get("Ua", 0)
                if ug1 <= -10 or ug2 <= 0:
                    return 0
                ug1_f = (ug1 + 10) / 8.0
                ua_f = 1.0 - float(np.exp(-3.0 * ua / ug2))
                ia_ma = ug1_f * ua_f * 100.0
                return int(round(ia_ma / 0.01))
            if name == "Ig2" and real:
                return 0
            return _HEATER.get(name, 100)

        client.set_param = MagicMock(side_effect=cap_set)
        client.get_param = MagicMock(side_effect=get_s)
        return wire_get_ia_real(client)

    def _run(self, refine: bool):
        client = self._make_tube_client()
        settings = ScanSettings(
            ua=ScanRange(10, 300, 30),
            ug1=ScanRange(-8, -2, 2),
            ug2=ScanRange(200, 200, 0),
            uh=6.3, ih=0.0,
            is_triode=False, ug2_track_ua=False,
            ua_settle_per_volt_s=0.0, ua_settle_base_s=0.0,
            ua_tolerance=1.0, ua_retries=1,
            ug1_settle_per_volt_s=0.0, ug1_settle_base_s=0.0,
            ug1_tolerance=0.1, ug1_retries=1,
            ug2_settle_per_volt_s=0.0, ug2_settle_base_s=0.0,
            ug2_tolerance=1.0, ug2_retries=1,
            ia_samples=1,
            calibration=CalibrationData(),
            refine_enabled=refine,
            refine_max_depth=2,
            refine_min_step_ua=3.0,
            refine_onset_ma=0.5,
            refine_curvature_thr=0.1,
            refine_gradient_ratio=2.5,
            refine_ig2_delta_min=0.5,
            refine_delta_ia_thr=0.15,
        )
        with patch("time.sleep"):
            return run_scan(client, settings)

    def test_refine_adds_points_but_stays_bounded(self):
        """Refine: more points than grid, but less than 3× grid."""
        grid_pts = self._run(refine=False)
        refined_pts = self._run(refine=True)

        assert len(refined_pts) > len(grid_pts), (
            "Refine should add at least one point (synthetic curve has a knee)")
        assert len(refined_pts) <= 3 * len(grid_pts), (
            f"Refine runaway: grid={len(grid_pts)}, refined={len(refined_pts)}")
