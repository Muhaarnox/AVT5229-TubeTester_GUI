"""The Curves plot on axes the data cannot fill.

An Ug2 axis asks for readings taken at several screen voltages. A
triode file carries no screen voltage at all — the plot read the key
straight and fell with ``KeyError``; a triode scanned by the instrument
carries zero, a pentode measured at one screen level carries that level
— both drew every curve as a vertical stroke. A point without a reading
of the abscissa has no place on the axis, readings of one level are one
abscissa, and a plot left with nothing says so instead of standing
empty.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import pytest

import pyqtgraph as pg

import app.plotting.curve_families as curve_families
from app.curve_marker import CurveMarker
from app.plotting.renderer import PlotRenderer
from i18n_setup import t
from lm19.label_formats import curve_end_label, format_label, slice_label
from lm19.constants import IG2_NEAR_ZERO_MA, UG2_CLUSTER_THR
from lm19.curve_data import _CURVES_X_META, _CURVES_Y_META
from lm19.plot_look import LABEL_DETAIL_NAMED
from tests._plots import asked_labels, curves_on, line_renderer, texts_on

# ── module local constants ──
SCREEN_AXIS = "Ug2"
UG1_LEVELS_V = (-12.0, -9.0, -6.0, -3.0)
UA_STEPS_V = (50.0, 100.0, 150.0, 200.0, 250.0)
SCREEN_LEVELS_V = (150.0, 200.0, 250.0)
MU = 20.0
PERVEANCE_MA = 0.02
NOTE_KEY = "plot.Curves_nothing_to_plot"
NOT_DRAWN_KEY = "plot.Curves_not_over_the_screen"
# What is read straight off the points, as against what is computed on
# a grid of them (Gm, Rp, mu are not computed along a screen axis).
GRID_PARAMS = ("Gm", "Rp", "mu")
RAW_PARAMS = tuple(y for y in _CURVES_Y_META if y not in GRID_PARAMS)


def _ia_ma(ua: float, ug1: float, screen: float) -> float:
    drive = ug1 + screen / MU + ua / (MU * 10.0)
    return PERVEANCE_MA * drive ** 1.5 * 100.0 if drive > 0 else 0.01


def _points(screen_of_point, with_screen: bool = True) -> List[Dict]:
    """A scan over the grid levels and anode steps; ``screen_of_point``
    (index of the point -> screen voltage) fills the screen readings."""
    points: List[Dict] = []
    for ug1 in UG1_LEVELS_V:
        for ua in UA_STEPS_V:
            screen = screen_of_point(len(points))
            point = {"ua": ua, "ug1": ug1,
                     "ia": _ia_ma(ua, ug1, screen), "series_id": 0}
            if with_screen:
                point["ug2"] = screen
                point["ig2"] = 0.1 * point["ia"]
            points.append(point)
    return points


def _triode_file() -> List[Dict]:
    """A triode as a third-party file holds it: no screen keys."""
    return _points(lambda _i: 0.0, with_screen=False)


def _triode_scan() -> List[Dict]:
    """A triode as the instrument scans it: the screen stands at zero."""
    return _points(lambda _i: 0.0)


def _one_screen_level() -> List[Dict]:
    """A pentode measured at one screen voltage; its readings differ by
    the noise of the reading, within what is gathered into one level."""
    noise = (0.0, 0.3, -0.2, 0.4, -0.4)
    assert max(noise) - min(noise) < UG2_CLUSTER_THR
    return _points(lambda i: SCREEN_LEVELS_V[0] + noise[i % len(noise)])


def _screen_sweep() -> List[Dict]:
    """A pentode whose every grid level was taken at several screens."""
    points: List[Dict] = []
    for screen in SCREEN_LEVELS_V:
        points.extend(_points(lambda _i, screen=screen: screen))
    return points


def _curves(renderer: PlotRenderer) -> int:
    """The curves the Curves plot holds."""
    return sum(len(curve.x) >= 2 for curve in curves_on(renderer.curves_plot))


def _note(renderer: PlotRenderer) -> Optional[str]:
    """The text of the note on an empty Curves plot, if it stands there."""
    notes = [item.toPlainText() for item in renderer.curves_plot.items()
             if isinstance(item, pg.TextItem) and item.toPlainText() in
             [_why_empty(y, x) for y in _CURVES_Y_META for x in _CURVES_X_META]]
    assert len(notes) <= 1
    return notes[0] if notes else None


def _why_empty(y_param: str, x_param: str) -> str:
    """What the plot has to say of itself: a slope is drawn over no screen
    voltage, whatever was measured - and "the data hold no such curves" sent
    the user of a scan at seven screen levels to measure again."""
    if y_param in GRID_PARAMS and x_param == SCREEN_AXIS:
        return t(NOT_DRAWN_KEY, y=y_param, drawn=", ".join(RAW_PARAMS))
    return t(NOTE_KEY, y=y_param, x=x_param)


def _with_a_line(y_param: str, curves: List[List[Dict]]) -> int:
    """How many of the curves have a line over their axis: the ratio of the
    currents has no figure where the tube draws no screen current."""
    return sum(1 for points in curves if y_param != "Ia/Ig2"
               or sum(p["ig2"] > IG2_NEAR_ZERO_MA for p in points) >= 2)


class TestFixturesTellTheCasesApart:

    def test_the_triode_file_has_no_screen_readings(self) -> None:
        assert not any("ug2" in p for p in _triode_file())

    def test_the_triode_scan_has_them_at_zero(self) -> None:
        assert {p["ug2"] for p in _triode_scan()} == {0.0}

    def test_one_level_reads_as_several_values(self) -> None:
        readings = {p["ug2"] for p in _one_screen_level()}
        assert len(readings) > 2

    def test_the_sweep_gives_each_grid_level_several_screens(self) -> None:
        for ug1 in UG1_LEVELS_V:
            screens = {p["ug2"] for p in _screen_sweep() if p["ug1"] == ug1}
            assert screens == set(SCREEN_LEVELS_V)

    def test_the_parameters_split_in_two(self) -> None:
        assert set(RAW_PARAMS) == {"Ia", "Ig2", "Pa", "Pig2", "Ia/Ig2"}
        assert SCREEN_AXIS in _CURVES_X_META


class TestAScreenAxisWithoutAScreenSweep:

    @pytest.mark.parametrize("y_param", list(_CURVES_Y_META))
    @pytest.mark.parametrize(
        "points_of", [_triode_file, _triode_scan, _one_screen_level],
        ids=lambda f: f.__name__)
    def test_nothing_is_drawn_and_the_plot_says_so(
            self, renderer: PlotRenderer, points_of, y_param: str) -> None:
        renderer.render_curves(points_of(), y_param=y_param,
                               x_param=SCREEN_AXIS)
        assert _curves(renderer) == 0
        assert _note(renderer) == _why_empty(y_param, SCREEN_AXIS)

    def test_points_without_a_screen_reading_stay_off_the_axis(
            self, renderer: PlotRenderer) -> None:
        mixed = _screen_sweep() + _triode_file()
        renderer.render_curves(mixed, y_param="Ia", x_param=SCREEN_AXIS)
        drawn = [curve.x for curve in curves_on(renderer.curves_plot) if len(curve.x) >= 2]
        assert len(drawn) == len(UG1_LEVELS_V)
        assert all(sorted(xs) == list(SCREEN_LEVELS_V) for xs in drawn)
        assert _note(renderer) is None


@pytest.mark.parametrize("tubes", [(0, 0), (0, 1)], ids=["one tube", "a tube each"])
@pytest.mark.parametrize("spread, slices", [(1.0, [100.0, 103.0]), (5.0, [101.5])],
                         ids=["two levels", "one level"])
def test_what_is_one_anode_voltage_is_a_setting(
        renderer: PlotRenderer, spread: float, slices: List[float],
        tubes: Tuple[int, int]) -> None:
    """Readings at 100 and at 103 V, drawn against the grid: sliced at both
    when a level is a volt wide, at one voltage when it is five -- whether
    one tube was read at the two or two tubes at one each."""
    points = [{"ua": ua, "ug1": ug1, "ia": _ia_ma(ua, ug1, 150.0), "series_id": tube}
              for ua, tube in zip((100.0, 103.0), tubes) for ug1 in UG1_LEVELS_V]
    renderer.ua_cluster_thr = spread
    assert renderer.ua_slice_levels(points, set()) == slices
    renderer.render_curves(points, y_param="Ia", x_param="Ug1")
    assert _curves(renderer) == max(len(slices), len(set(tubes)))


class TestACurveAlongTheScreenIsTakenAtOneAnodeVoltage:
    """Points of every Ua strung on one line by their screen voltage
    run back and forth across the plot: a curve along Ug2 belongs to
    one anode voltage, the one nearest to the supply of the analysis."""

    def _lines(self, renderer: PlotRenderer) -> List[tuple]:
        return [(list(curve.x), list(curve.y)) for curve in curves_on(renderer.curves_plot) if len(curve.x) >= 2]

    def _labels(self, renderer: PlotRenderer) -> List[str]:
        return [label.text for label in asked_labels(renderer.curves_plot)]

    def test_the_fixture_has_every_ua_at_every_screen(self) -> None:
        for screen in SCREEN_LEVELS_V:
            assert {p["ua"] for p in _screen_sweep()
                    if p["ug2"] == screen} == set(UA_STEPS_V)

    @pytest.mark.parametrize("supply, taken", [
        (148.0, 150.0), (201.0, 200.0), (20.0, 50.0), (900.0, 250.0)])
    def test_the_ua_nearest_to_the_supply_is_taken(
            self, renderer: PlotRenderer, supply: float,
            taken: float) -> None:
        renderer.render_curves(_screen_sweep(), y_param="Ia",
                               x_param=SCREEN_AXIS, ub_ref=supply)
        lines = self._lines(renderer)
        assert len(lines) == len(UG1_LEVELS_V)
        for (xs, ys), ug1 in zip(lines, sorted(UG1_LEVELS_V)):
            assert xs == list(SCREEN_LEVELS_V)
            assert ys == pytest.approx(
                [_ia_ma(taken, ug1, screen) for screen in SCREEN_LEVELS_V])

    def test_every_curve_runs_one_way_along_the_axis(
            self, renderer: PlotRenderer) -> None:
        renderer.render_curves(_screen_sweep(), y_param="Ia",
                               x_param=SCREEN_AXIS, ub_ref=150.0)
        for xs, _ys in self._lines(renderer):
            assert xs == sorted(xs) and len(set(xs)) == len(xs)

    def _title(self, renderer: PlotRenderer) -> str:
        return renderer.curves_plot.getPlotItem().titleLabel.text

    def test_the_title_names_the_anode_voltage(
            self, renderer: PlotRenderer) -> None:
        """Once, over the plot: at the end of every curve it ran off the
        edge of the plot."""
        renderer.render_curves(_screen_sweep(), y_param="Ia",
                               x_param=SCREEN_AXIS, ub_ref=201.0)
        assert slice_label(200.0, LABEL_DETAIL_NAMED, t("common.V")) in self._title(renderer)
        assert sorted(self._labels(renderer)) == sorted(
            curve_end_label(ug1) for ug1 in UG1_LEVELS_V)

    def test_tubes_measured_at_other_anode_voltages_say_so_each(
            self, renderer: PlotRenderer) -> None:
        """The second tube has nothing near 200 V: its curves are taken at
        its own voltage, which no title can tell for both."""
        other = [dict(p, series_id=1, ua=p["ua"] + 40.0) for p in _screen_sweep()]
        renderer.render_curves(_screen_sweep() + other, y_param="Ia",
                               x_param=SCREEN_AXIS, ub_ref=200.0)
        at = [slice_label(ua, LABEL_DETAIL_NAMED, t("common.V")) for ua in (200.0, 190.0)]
        assert not any(voltage in self._title(renderer) for voltage in at)
        assert sorted(self._labels(renderer)) == sorted(
            f"{curve_end_label(ug1)} @ {voltage}" for ug1 in UG1_LEVELS_V for voltage in at)

    def test_without_a_supply_the_middle_ua_is_taken(
            self, renderer: PlotRenderer) -> None:
        renderer.render_curves(_screen_sweep(), y_param="Ia",
                               x_param=SCREEN_AXIS)
        middle = sorted(UA_STEPS_V)[len(UA_STEPS_V) // 2]
        (first, *_rest) = self._lines(renderer)
        assert first[1] == pytest.approx(
            [_ia_ma(middle, min(UG1_LEVELS_V), s) for s in SCREEN_LEVELS_V])

    def test_readings_of_one_anode_step_are_one_voltage(
            self, renderer: PlotRenderer) -> None:
        """The anode voltage is read back with every point; readings of
        one step differ by a volt and are still that step."""
        noisy = [dict(p, ua=p["ua"] + 0.4 * ((i % 3) - 1))
                 for i, p in enumerate(_screen_sweep())]
        renderer.render_curves(noisy, y_param="Ia", x_param=SCREEN_AXIS,
                               ub_ref=150.0)
        lines = self._lines(renderer)
        assert len(lines) == len(UG1_LEVELS_V)
        assert all(xs == list(SCREEN_LEVELS_V) for xs, _ys in lines)

    def test_the_plot_manager_hands_the_supply_of_the_panel(self) -> None:
        from unittest.mock import MagicMock

        from app.plot_manager import PlotManager

        supply = 317.0
        panel = MagicMock()
        panel.ub_spin.value.return_value = supply
        widgets = {"amp_control_panel": panel,
                   "curves_y_combo": MagicMock(**{
                       "currentText.return_value": "Ia"}),
                   "curves_x_combo": MagicMock(**{
                       "currentText.return_value": SCREEN_AXIS}),
                   "plot_line_width": MagicMock(**{
                       "value.return_value": 2.0})}
        fake_renderer = MagicMock()
        manager = PlotManager(fake_renderer, widgets)
        manager._render_curves(_screen_sweep())
        assert fake_renderer.render_curves.call_args.kwargs["ub_ref"] == supply


class TestAScreenAxisWithAScreenSweep:

    @pytest.mark.parametrize("y_param", RAW_PARAMS)
    def test_what_is_read_off_the_points_is_drawn(
            self, renderer: PlotRenderer, y_param: str) -> None:
        renderer.render_curves(_screen_sweep(), y_param=y_param,
                               x_param=SCREEN_AXIS)
        middle = sorted(UA_STEPS_V)[len(UA_STEPS_V) // 2]
        assert _curves(renderer) == _with_a_line(y_param, [
            [p for p in _screen_sweep() if p["ug1"] == ug1 and p["ua"] == middle]
            for ug1 in UG1_LEVELS_V])
        drawn = curves_on(renderer.curves_plot)
        assert len({curve.opts["pen"].color().name() for curve in drawn}) == len(drawn)
        assert _note(renderer) is None

    @pytest.mark.parametrize("y_param", GRID_PARAMS)
    def test_what_is_computed_on_a_grid_is_not_and_the_plot_says_so(
            self, renderer: PlotRenderer, y_param: str) -> None:
        renderer.render_curves(_screen_sweep(), y_param=y_param,
                               x_param=SCREEN_AXIS)
        assert _curves(renderer) == 0
        assert _note(renderer) == _why_empty(y_param, SCREEN_AXIS)

    def test_the_span_of_one_level_is_not_a_sweep_and_one_more_volt_is(
            self, renderer: PlotRenderer) -> None:
        def two_screens(apart: float) -> List[Dict]:
            return (_points(lambda _i: SCREEN_LEVELS_V[0])
                    + _points(lambda _i: SCREEN_LEVELS_V[0] + apart))

        renderer.render_curves(two_screens(UG2_CLUSTER_THR), y_param="Ia",
                               x_param=SCREEN_AXIS)
        assert _curves(renderer) == 0
        renderer.render_curves(two_screens(UG2_CLUSTER_THR + 1.0),
                               y_param="Ia", x_param=SCREEN_AXIS)
        assert _curves(renderer) == len(UG1_LEVELS_V)


class TestAParameterOfTheScreen:
    """Screen current, screen dissipation and the current ratio are
    drawn only for a series that carries readings of the screen."""

    def _pentode_without_screen_current(self) -> List[Dict]:
        return [{key: value for key, value in point.items() if key != "ig2"}
                for point in _screen_sweep()]

    def test_the_parameters_are_those_that_read_the_screen_current(
            self) -> None:
        one = {"ua": 100.0, "ug1": -5.0, "ug2": 200.0, "ia": 20.0,
               "ig2": 2.0}
        other = dict(one, ig2=4.0)
        reading_it = [
            y for y in RAW_PARAMS
            if curve_families.read_values([one], y)
            != curve_families.read_values([other], y)]
        assert tuple(reading_it) == curve_families._SCREEN_Y_PARAMS

    @pytest.mark.parametrize("x_param", ["Ua", "Ug1"])
    @pytest.mark.parametrize("y_param", curve_families._SCREEN_Y_PARAMS)
    @pytest.mark.parametrize(
        "points_of", [_triode_file, _triode_scan,
                      "_pentode_without_screen_current"],
        ids=lambda f: f if isinstance(f, str) else f.__name__)
    def test_a_series_without_them_is_not_drawn(
            self, renderer: PlotRenderer, points_of, y_param: str,
            x_param: str) -> None:
        points = (getattr(self, points_of)() if isinstance(points_of, str)
                  else points_of())
        renderer.render_curves(points, y_param=y_param, x_param=x_param)
        assert _curves(renderer) == 0
        assert _note(renderer) == t(NOTE_KEY, y=y_param, x=x_param)

    @pytest.mark.parametrize("y_param", curve_families._SCREEN_Y_PARAMS)
    def test_a_pentode_with_them_is_drawn(
            self, renderer: PlotRenderer, y_param: str) -> None:
        renderer.render_curves(_one_screen_level(), y_param=y_param,
                               x_param="Ua")
        assert _curves(renderer) == _with_a_line(y_param, [
            [p for p in _one_screen_level() if p["ug1"] == ug1] for ug1 in UG1_LEVELS_V])
        assert _note(renderer) is None

    def test_no_screen_current_is_a_gap_in_the_ratio(self, renderer: PlotRenderer) -> None:
        """A cut-off tube draws no screen current: the ratio of its currents
        was drawn as zero there, a line down to the axis that says "the
        screen takes everything"."""
        points = [{"ua": ua, "ug1": -5.0, "ug2": 200.0, "ia": ia, "ig2": ig2, "series_id": 0}
                  for ua, ia, ig2 in ((50.0, 9.0, 3.0), (100.0, 20.0, 4.0), (150.0, 21.0, 0.01),
                                      (200.0, 24.0, 3.0), (250.0, 25.0, 0.0))]
        renderer.render_curves(points, y_param="Ia/Ig2", x_param="Ua")
        (line,) = [item for item in renderer.curves_plot.listDataItems()
                   if item.getData()[0] is not None and len(item.getData()[0])]
        assert line.getData()[1].tolist() == pytest.approx(
            [3.0, 5.0, math.nan, 8.0, math.nan], nan_ok=True)
        assert line.opts["connect"] == "finite"
        # its label stands at the last figure there is, and the marker reads
        # no figure in the gap
        (label,) = texts_on(renderer.curves_plot)
        assert label.curve_end == (200.0, 8.0)
        (curve,) = renderer.on_curves.marker._curves
        assert CurveMarker._interp_y(curve, 75.0) == pytest.approx(4.0)
        assert CurveMarker._interp_y(curve, 150.0) is None

    @pytest.mark.parametrize("y_param", ["Ia", "Pa"])
    def test_what_the_anode_gives_is_drawn_for_a_triode(
            self, renderer: PlotRenderer, y_param: str) -> None:
        renderer.render_curves(_triode_scan(), y_param=y_param, x_param="Ua")
        assert _curves(renderer) == len(UG1_LEVELS_V)
        assert _note(renderer) is None

    def test_of_two_series_the_one_with_a_screen_is_drawn(
            self, renderer: PlotRenderer) -> None:
        other_sid = 1
        triode = [dict(p, series_id=other_sid) for p in _triode_scan()]
        renderer.render_curves(_one_screen_level() + triode, y_param="Ig2",
                               x_param="Ua")
        assert _curves(renderer) == len(UG1_LEVELS_V)
        assert _note(renderer) is None


class TestTheNote:

    def test_it_leaves_with_the_next_plot_that_has_curves(
            self, renderer: PlotRenderer) -> None:
        renderer.render_curves(_triode_scan(), y_param="Ia",
                               x_param=SCREEN_AXIS)
        assert _note(renderer) is not None
        renderer.render_curves(_triode_scan(), y_param="Ia", x_param="Ua")
        assert _curves(renderer) == len(UG1_LEVELS_V)
        assert _note(renderer) is None

    def test_a_plot_without_data_carries_none(
            self, renderer: PlotRenderer) -> None:
        renderer.render_curves([], y_param="Ia", x_param=SCREEN_AXIS)
        assert _note(renderer) is None

    def test_it_does_not_move_the_view(self, renderer: PlotRenderer) -> None:
        """The note is no data: the automatic range, which a paint
        brings up to date, must not close in on its text."""
        box = renderer.curves_plot.getPlotItem().getViewBox()
        box.updateAutoRange()
        before = box.viewRange()
        renderer.render_curves(_triode_scan(), y_param="Ia",
                               x_param=SCREEN_AXIS)
        assert _note(renderer) is not None
        box.updateAutoRange()
        assert box.viewRange() == before

    def test_the_other_curve_plot_says_it_too(
            self, renderer: PlotRenderer) -> None:
        one_point_per_slice = [
            {"ua": 100.0 + 10.0 * i, "ug1": -5.0, "ia": 10.0 + i,
             "series_id": 0} for i in range(4)]
        renderer.render_transfer(one_point_per_slice)
        texts = [item.toPlainText()
                 for item in renderer.transfer_plot.items()
                 if isinstance(item, pg.TextItem)]
        assert t(NOTE_KEY, y="Ia", x="Ug1") in texts


def test_the_axis_is_chosen_from_the_three_voltages_the_anode_first(window: Any) -> None:
    combo = window.curves_x_combo
    assert [combo.itemText(at) for at in range(combo.count())] == ["Ua", "Ug1", "Ug2"]
    assert combo.currentText() == "Ua"


@pytest.mark.usefixtures("qapp")
class TestWhatTheMarkerReadsOfASlope:

    @pytest.mark.parametrize("along, across", [("Ua", "Ug1"), ("Ug1", "Ua")])
    def test_the_voltage_of_the_axis_runs_with_the_curve_the_other_stands(
            self, along: str, across: str) -> None:
        """The hint named the anode voltage of a curve for its grid voltage as
        soon as the two were taken for one another."""
        renderer = line_renderer()
        renderer.render_curves(_triode_scan(), y_param="Gm", x_param=along)
        curves = renderer.on_curves.curves
        assert len(curves) > 1
        for curve in curves:
            assert list(curve.extra[along]) == list(curve.x) and len(set(curve.x)) > 1
            (stands_at,) = set(curve.extra[across])
            assert curve.label == format_label(across.lower(), stands_at)
