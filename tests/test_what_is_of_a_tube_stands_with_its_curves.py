"""What the plots show of a tube beside its curves stands there with those curves.

Of several tubes the limits were those of the one the maps were drawn for: 12 W of an
EL84 over the curves of an ECC82, and they stayed when the EL84 was hidden. Its nominal
slope lay across the slopes of the others without a name. And the rest point of the
stage on the amplifier panel stood on the map of another tube, where that one takes
something else.
"""
from __future__ import annotations

import re
from typing import Any, Collection, Dict, Iterator, List, Sequence, Set, Tuple

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6.QtCore import QRectF
from PySide6.QtWidgets import QApplication

from app.main_window import MainWindow
from app.plotting import PlotRenderer
from app.plotting.curve_families import NominalSlope
from app.plotting.line_names import keep_apart
from app.plotting.line_plot import SeriesShown
from app.plotting.overlays import PlaceLimits, ScreenLimit, TubeLimits, draw_pa_hyperbola, draw_the_limits_in_sight
from app.plotting.plot_2d import LimitsToTheEdges
from app.series_choice import SCAN_SERIES
from lm19.amp_engine import AmplifierEngine, AmpParams
from lm19.constants import TOPOLOGY_PENTODE
from lm19.curve_data import CURVE_GM, CURVE_IA, CURVE_PA, CURVE_UA, CURVE_UG1
from lm19.label_formats import PARTS_SEPARATOR, format_label
from lm19.plot_style import TRANSFER_DIM_OPACITY
from lm19.scan.events import SCAN_EVENT_CURVE_DONE
from tests._plots import full_renderer, texts_on
from tests.test_limits_follow_the_tube_of_the_data import _points, _select, _two_tubes

ONE, TWO, THREE = 1, 2, 3
SCREEN_V = 250.0


# ── the limits ──

UA_VIEW, IA_VIEW = (0.0, 400.0), (0.0, 200.0)
EL84 = PlaceLimits("EL84", 12.0, 300.0, 65.0)
ECC82 = PlaceLimits("ECC82", 2.75, 300.0, 20.0)
EL34 = PlaceLimits("EL34", 25.0, 300.0, 150.0)


@pytest.fixture
def plot(qapp: Any) -> Iterator[pg.PlotWidget]:
    made = pg.PlotWidget()
    made.resize(700, 500)
    made.getPlotItem().getViewBox().setRange(xRange=UA_VIEW, yRange=IA_VIEW, padding=0)
    made.show()
    yield made
    made.close()


def _drawn(plot: pg.PlotWidget, places: Dict, in_sight: Collection[int] = (ONE, TWO, THREE),
           chosen: str = "EL84") -> Tuple[int, List[str]]:
    """How many fillings the limits have, and the names written on their lines - from
    the highest limit of the power down, of the voltage, of the current down."""
    marks = draw_the_limits_in_sight(plot, TubeLimits(places=places, chosen=chosen), lambda sid: sid in in_sight)
    return sum(isinstance(mark, pg.FillBetweenItem) for mark in marks), [name.toPlainText() for name in _names_of(marks)]


def _names_of(marks: Sequence[Any]) -> List[pg.TextItem]:
    return [name for name in (getattr(mark, "label", mark) for mark in marks) if isinstance(name, pg.TextItem)]


def _name(limit: str, value: float, tube: str) -> str:
    return format_label(limit, limit=value) + PARTS_SEPARATOR + tube


def test_those_of_the_tube_chosen_need_no_name(plot: pg.PlotWidget) -> None:
    assert _drawn(plot, {ONE: EL84, TWO: EL84}) == (3, [])
    # ... nor those of the window over a plot without curves
    assert _drawn(plot, {None: EL84}, in_sight=()) == (3, [])


def test_those_of_another_tube_alone_say_so(plot: pg.PlotWidget) -> None:
    assert _drawn(plot, {TWO: ECC82}) == (3, [
        _name("pa_max", 2.75, "ECC82"), _name("ua_max", 300.0, "ECC82"), _name("ia_max", 20.0, "ECC82")])


def test_of_several_each_has_its_own_and_nothing_is_filled(plot: pg.PlotWidget) -> None:
    """(what is over the limit of one lies among the curves of another)"""
    fillings, names = _drawn(plot, {ONE: EL84, TWO: ECC82})
    assert fillings == 0 and names == [
        _name("pa_max", 12.0, "EL84"), _name("pa_max", 2.75, "ECC82"),
        _name("ua_max", 300.0, "EL84, ECC82"),              # one line, of both
        _name("ia_max", 65.0, "EL84"), _name("ia_max", 20.0, "ECC82")]


@pytest.mark.parametrize("in_sight, fillings, tubes", [
    ((ONE,), 3, set()), ((TWO,), 3, {"ECC82"}), ((ONE, TWO), 0, {"EL84", "ECC82", "EL84, ECC82"}), ((), 0, set())])
def test_a_tube_out_of_sight_leaves_none(plot: pg.PlotWidget, in_sight: Tuple[int, ...], fillings: int,
                                         tubes: Collection[str]) -> None:
    filled, names = _drawn(plot, {ONE: EL84, TWO: ECC82}, in_sight=in_sight)
    assert filled == fillings and {name.split(PARTS_SEPARATOR)[-1] for name in names} == tubes


def test_a_tube_nobody_has_a_card_of_has_no_name_there(plot: pg.PlotWidget) -> None:
    """(its limits are those of the window)"""
    unknown = PlaceLimits("", 12.0, 300.0, 65.0)
    assert _drawn(plot, {ONE: unknown}) == (3, [])
    fillings, names = _drawn(plot, {ONE: unknown, TWO: ECC82})
    assert fillings == 0 and names == [
        _name("pa_max", 2.75, "ECC82"), _name("ua_max", 300.0, "ECC82"), _name("ia_max", 20.0, "ECC82")]


def test_one_that_is_not_asked_for_or_not_known_is_not_drawn(plot: pg.PlotWidget) -> None:
    asked = {ONE: PlaceLimits("EL84", None, 300.0, 0.0), TWO: PlaceLimits("ECC82", None, 0.0, 20.0)}
    assert _drawn(plot, asked) == (0, [_name("ua_max", 300.0, "EL84"), _name("ia_max", 20.0, "ECC82")])


# ── their names ──

# The limits of nine tubes, some of them next to one another.
MANY = {sid: PlaceLimits(f"tube {sid}", watts, volts, milliamperes) for sid, (watts, volts, milliamperes) in enumerate((
    (12.0, 300.0, 65.0), (2.75, 310.0, 20.0), (25.0, 200.0, 150.0), (11.0, 220.0, 140.0), (3.0, 350.0, 25.0),
    (35.0, 380.0, 180.0), (1.0, 250.0, 8.0), (14.0, 260.0, 70.0), (9.0, 330.0, 45.0)), 1)}
LEGEND = QRectF(60.0, 40.0, 220.0, 100.0)


def _stand_apart(rooms: Sequence[QRectF]) -> bool:
    letters = [room.adjusted(4.0, 4.0, -4.0, -4.0) for room in rooms]
    return not any(one.intersects(other) for turn, one in enumerate(letters) for other in letters[turn + 1:])


@pytest.mark.parametrize("places", [{ONE: EL84, TWO: ECC82, THREE: EL34}, MANY], ids=["three tubes", "nine tubes"])
def test_keep_apart_and_off_the_legend(plot: pg.PlotWidget, places: Dict[int, PlaceLimits]) -> None:
    """Six and more limits of the power on a plot broke the drawing."""
    plot.resize(1190, 640)
    QApplication.processEvents()
    marks = draw_the_limits_in_sight(plot, TubeLimits(places=places, chosen="EL84"), lambda _sid: True)
    names, view = _names_of(marks), plot.getPlotItem().getViewBox()
    assert len(names) == len({limits.pa_max for limits in places.values()}) + len(
        {limits.ua_max for limits in places.values()}) + len({limits.ia_max for limits in places.values()})
    keep_apart(names, [LEGEND], view.sceneBoundingRect())
    rooms = [name.sceneBoundingRect() for name in names]
    assert _stand_apart([LEGEND, *rooms])
    # that of the highest limit of the power goes over its curve, any other under its own
    of_power = [name for name in names if name.toPlainText().startswith("Pa_max")]
    assert [(name.anchor.x(), name.anchor.y()) for name in of_power] == [(0.0, 1.0)] + [(1.0, 0.0)] * (len(of_power) - 1)
    assert all(view.sceneBoundingRect().adjusted(-4.0, -4.0, 4.0, 4.0).contains(room) for room in rooms)


def test_are_not_struck_through_by_the_lines_of_others(plot: pg.PlotWidget) -> None:
    """2.75 W of an ECC82 over the middle of its hyperbola stood right on its 20 mA."""
    marks = draw_the_limits_in_sight(plot, TubeLimits(places={
        ONE: PlaceLimits("a tube", 4.4, 300.0, 22.0), TWO: PlaceLimits("another", 25.0, 210.0, 120.0)}, chosen=""), lambda _sid: True)
    names, view = _names_of(marks), plot.getPlotItem().getViewBox()
    keep_apart(names, (), view.sceneBoundingRect())
    strips = [strip for name in names for strip in name.lines_over(view.sceneBoundingRect())]
    assert len(names) == 6 and len(strips) == 4
    assert [name.toPlainText() for name in names
            if any(name.sceneBoundingRect().adjusted(4.0, 4.0, -4.0, -4.0).intersects(strip) for strip in strips)] == []


@pytest.mark.parametrize("volts, milliamperes, in_the_view", [
    ((0.0, 400.0), (0.0, 200.0), {"Pa_max=12W", "Pa_max=2.75W", "Ua_max=300V", "Ia_max=65mA", "Ia_max=20mA"}),
    ((0.0, 400.0), (0.0, 45.0), {"Pa_max=12W", "Pa_max=2.75W", "Ua_max=300V", "Ia_max=20mA"}),
    ((0.0, 320.0), (0.0, 15.0), {"Pa_max=2.75W", "Ua_max=300V"}),
    ((150.0, 260.0), (30.0, 60.0), {"Pa_max=12W"}),
    ((20.0, 60.0), (150.0, 190.0), set())])
def test_stand_by_their_lines_in_any_view(plot: pg.PlotWidget, volts: Tuple[float, float],
                                          milliamperes: Tuple[float, float], in_the_view: Set[str]) -> None:
    """Put there once, the name of 12 W was gone with the next zoom; and with the axis at
    20 mA it stood by the upper edge of the plot, along which its curve was drawn on."""
    limits = LimitsToTheEdges(plot, lambda: None)
    limits.show([lambda: draw_the_limits_in_sight(
        plot, TubeLimits(places={ONE: EL84, TWO: ECC82}, chosen=""), lambda _sid: True)])
    assert _stand_apart([name.sceneBoundingRect() for name in limits.names()])          # (as they are drawn)
    view = plot.getPlotItem().getViewBox()
    view.setRange(xRange=volts, yRange=milliamperes, padding=0)
    keep_apart(limits.names(), (), view.sceneBoundingRect())
    shown = {name.toPlainText().split(PARTS_SEPARATOR)[0]: name for name in limits.names() if name.isVisible()}
    assert set(shown) == in_the_view
    for text, name in shown.items():
        ua, ia = name.mapToView(pg.Point(0, 0)).x(), name.mapToView(pg.Point(0, 0)).y()
        limit = float(re.search(r"=([\d.]+)", text).group(1))
        by_its_line = {"P": ua * ia / 1000.0, "U": ua, "I": ia}[text[0]]
        assert by_its_line == pytest.approx(limit, rel=0.01), text
        assert view.sceneBoundingRect().adjusted(-4.0, -4.0, 4.0, 4.0).contains(name.sceneBoundingRect()), text


def test_the_hyperbola_is_not_drawn_along_the_edge_of_the_plot(plot: pg.PlotWidget) -> None:
    (curve, name) = draw_pa_hyperbola(plot, 12.0, "EL84", filled=False)
    ua, ia = curve.getData()
    assert ua * ia == pytest.approx(np.full_like(ua, 12000.0)) and ia.max() == pytest.approx(IA_VIEW[1])
    # the name of the highest limit goes over its curve - nothing is measured there -, any other under
    view = plot.getPlotItem().getViewBox()
    (_curve, other) = draw_pa_hyperbola(plot, 2.75, "ECC82", filled=False, highest=False)
    keep_apart([name, other], (), view.sceneBoundingRect())
    assert [(one.anchor.x(), one.anchor.y()) for one in (name, other)] == [(0.0, 1.0), (1.0, 0.0)]
    view.setRange(xRange=UA_VIEW, yRange=(0.0, 25.0), padding=0)
    assert draw_pa_hyperbola(plot, 12.0, "EL84") == []


def test_the_labels_are_laid_out_anew_once_the_limits_were(renderer: PlotRenderer) -> None:
    """... of the tubes that are left, when one is taken off the plot."""
    renderer.render_plot_2d(BOTH, SERIES, limits=TubeLimits(places={ONE: EL84, TWO: ECC82}, chosen="EL84"))
    layout = renderer.on_2d.labels
    layout._timer.stop()
    renderer._limits.draw_anew()
    assert layout._timer.isActive()


@pytest.mark.parametrize("top_ma, how_many", [(25.0, 3), (45.0, 4), (110.0, 5)])
def test_do_not_lie_on_the_labels_of_the_curves(renderer: PlotRenderer, top_ma: float, how_many: int) -> None:
    view = renderer.plot.getPlotItem().getViewBox()
    renderer.plot.resize(700, 500)
    view.setRange(xRange=(0.0, 330.0), yRange=(0.0, top_ma), padding=0)
    renderer.plot.show()
    renderer.render_plot_2d(BOTH, SERIES, limits=TubeLimits(places={ONE: EL84, TWO: ECC82}, chosen="EL84"))
    renderer.on_2d.labels.lay_out()
    names = [name for name in renderer._limits.names() if name.isVisible()]
    labels = renderer.on_2d.labels.shown()
    assert len(names) == how_many and len(labels) >= 3
    under = [(name.toPlainText(), label.toPlainText()) for name in names for label in labels
             if name.sceneBoundingRect().adjusted(1, 4, -1, -4).intersects(label.sceneBoundingRect().adjusted(1, 4, -1, -4))]
    assert not under
    renderer.plot.close()


def test_and_nothing_lies_under_what_the_plot_says_of_the_screen_power(renderer: PlotRenderer) -> None:
    renderer.plot.resize(700, 500)
    renderer.plot.show()
    renderer.render_plot_2d(BOTH, SERIES, limits=TubeLimits(
        places={ONE: EL84}, chosen="ECC82", screens={sid: ScreenLimit(50.0) for sid in (ONE, TWO)}))
    # (no reading is over 50 W: that is said at the top, over the middle of the plot)
    (words,) = renderer.on_2d.labels._notes()
    view = renderer.plot.getPlotItem().getViewBox()
    assert view.sceneBoundingRect().contains(words.center()) and words.width() > 50.0
    at = view.mapSceneToView(words.center())
    curve = max(renderer.on_2d.curves, key=lambda one: one.y[-1])
    (ua_lo, ua_hi), (ia_lo, ia_hi) = view.viewRange()
    shift = curve.x[-1] - at.x() + (ua_hi - ua_lo) * 0.03, curve.y[-1] - at.y()
    view.setRange(xRange=(ua_lo + shift[0], ua_hi + shift[0]), yRange=(ia_lo + shift[1], ia_hi + shift[1]), padding=0)
    renderer.on_2d.labels.lay_out()
    (words,) = renderer.on_2d.labels._notes()
    written = [*renderer.on_2d.labels.shown(), *(name for name in renderer._limits.names() if name.isVisible())]
    assert written and not any(
        one.sceneBoundingRect().adjusted(1.0, 4.0, -1.0, -4.0).intersects(words) for one in written)
    renderer.plot.close()


def _named(window: MainWindow) -> List[str]:
    """The tubes named at a hyperbola of the 2D plot, from the highest down."""
    return [text.toPlainText().split(PARTS_SEPARATOR)[-1] for text in texts_on(window.plot_renderer.plot)
            if text.toPlainText().startswith("Pa_max")]


def test_the_lists_of_the_window_take_them_off_and_bring_them_back(window: MainWindow) -> None:
    one, other = _two_tubes(window)
    _select(window, one)
    window.pa_max_cb.setChecked(True)
    window._on_compare_show_main_plot(
        _points(one.tube_type, ONE) + _points(other.tube_type, TWO), {ONE: "first", TWO: "second"}, {})
    both = [lamp.tube_type for lamp in sorted((one, other), key=lambda lamp: -lamp.pa_max)]
    assert _named(window) == both
    for ticked, whose in ([TWO], [other.tube_type]), ([ONE], []), ([ONE, TWO], both):
        window.lamp_display_combo.set_checked_values(ticked)
        window.lamp_display_combo.selectionChanged.emit()
        assert _named(window) == whose


def test_the_names_follow_the_type_chosen(window: MainWindow) -> None:
    """The fields of another type redraw the plot one by one, and its card came to the
    plots after them all: over an EL84 and an ECC82 stood "12 W of an ECC82"."""
    one, other = _two_tubes(window)
    _select(window, other)
    window.pa_max_cb.setChecked(True)
    window._on_compare_show_main_plot(
        _points(one.tube_type, ONE) + _points(other.tube_type, TWO), {ONE: "first", TWO: "second"}, {})
    both = [lamp.tube_type for lamp in sorted((one, other), key=lambda lamp: -lamp.pa_max)]
    for chosen in (one, other, one):
        _select(window, chosen)
        assert _named(window) == both, chosen.tube_type
    # one tube alone on the plot: it has a name while another is chosen
    window.lamp_display_combo.set_checked_values([ONE])
    window.lamp_display_combo.selectionChanged.emit()
    for chosen, whose in ((one, []), (other, [one.tube_type]), (one, [])):
        _select(window, chosen)
        assert _named(window) == whose, chosen.tube_type


def test_a_tube_there_is_no_card_of_is_not_called_by_the_one_chosen(window: MainWindow) -> None:
    one, other = _two_tubes(window)
    _select(window, one)
    window.pa_max_cb.setChecked(True)
    window._on_compare_show_main_plot(
        _points("NOBODY'S", ONE) + _points(other.tube_type, TWO), {ONE: "first", TWO: "second"}, {})
    assert _named(window) == [other.tube_type]
    manager = window.plot_mgr
    assert {sid: limits.tube for sid, limits in manager._place_limits().items()} == {ONE: "", TWO: other.tube_type}
    assert {slope.name for slope in manager._nominal_slopes()} <= {"", other.tube_type}


def test_a_scan_under_way_has_its_own_before_its_first_curve(
        window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    """... beside the tube left on the plot from Compare."""
    one, other = _two_tubes(window)
    _select(window, one)
    window.pa_max_cb.setChecked(True)
    window._on_compare_show_main_plot(_points(other.tube_type, ONE), {ONE: "left there"}, {})
    manager = window.plot_mgr
    assert set(manager._place_limits()) == {ONE} and _named(window) == [other.tube_type]
    monkeypatch.setattr(manager, "a_scan_goes_on", lambda: True)
    both = [lamp.tube_type for lamp in sorted((one, other), key=lambda lamp: -lamp.pa_max)]
    # nothing measured yet, and a few points of its first curve: it is in no list
    begun = _points(one.tube_type, SCAN_SERIES)[:3]
    for points in ([], begun):
        manager.points = [*manager.points, *points]
        manager.render_2d_only()
        assert set(manager._place_limits()) == {None, ONE} and _named(window) == both
    # its first curve done, it is a series like any other
    manager.refresh_lamp_combos()
    assert {sid: limits.tube for sid, limits in manager._place_limits().items()} == {
        SCAN_SERIES: one.tube_type, ONE: other.tube_type}


def test_and_after_it_they_go_with_its_curves(window: MainWindow) -> None:
    one, other = _two_tubes(window)
    _select(window, one)
    window.pa_max_cb.setChecked(True)
    window._on_compare_show_main_plot(_points(other.tube_type, ONE), {ONE: "left there"}, {})
    manager, lamps = window.plot_mgr, window.lamp_display_combo
    window.scan_in_progress = True
    manager.set_scan_ug2_track(False)
    manager.scan_mode, manager.scan_tube_type = TOPOLOGY_PENTODE, one.tube_type
    manager.render_all()
    both = [lamp.tube_type for lamp in sorted((one, other), key=lambda lamp: -lamp.pa_max)]
    assert _named(window) == both
    curve = [p for p in _points(one.tube_type, SCAN_SERIES) if p["ug1"] == -9.0]
    for point in (*curve, {"event": SCAN_EVENT_CURVE_DONE, "ug1": -9.0, "ug2": SCREEN_V}):
        window._on_point(point)
    assert _named(window) == both
    for ticked, whose in ([ONE], [other.tube_type]), ([SCAN_SERIES, ONE], both):
        lamps.set_checked_values(ticked)
        lamps.selectionChanged.emit()
        assert _named(window) == whose
    window.scan_in_progress = False


# ── the renderer with two tubes on every plot ──

def _family(sid: int, gain: float) -> List[Dict]:
    return [{"ua": float(ua), "ug1": ug1, "ug2": SCREEN_V, "ig2": 4.0, "series_id": sid,
             "ia": gain * (4.0 * (ug1 + 12.0) + 0.02 * ua)}
            for ug1 in (-10.0, -8.0, -6.0, -4.0) for ua in range(50, 301, 50)]


BOTH = _family(ONE, 1.0) + _family(TWO, 0.6)
SERIES = SeriesShown(labels={ONE: "one", TWO: "two"}, ids=[ONE, TWO])
ALL = BOTH + _family(THREE, 0.8)
ALL_SERIES = SeriesShown(labels={**SERIES.labels, THREE: "three"}, ids=[ONE, TWO, THREE])


@pytest.fixture
def renderer(qapp: Any) -> PlotRenderer:
    return full_renderer()


def test_the_nominal_slope_goes_with_the_curves_of_its_tube(renderer: PlotRenderer) -> None:
    slopes = [NominalSlope(4.0, frozenset({ONE, THREE}), "EL84"), NominalSlope(2.2, frozenset({TWO}), "ECC82")]
    renderer.render_curves(ALL, CURVE_GM, CURVE_UA, ALL_SERIES, nominal_slopes=slopes)

    def lines() -> List[str]:
        return [item.label.format for item in renderer.curves_plot.getPlotItem().items
                if isinstance(item, pg.InfiniteLine) and item.isVisible() and hasattr(item, "label")]

    of_one, of_two = (f"S nom={slope.value:.1f}{PARTS_SEPARATOR}{slope.name}" for slope in slopes)
    assert lines() == [of_one, of_two]
    for in_sight, left in ({TWO}, [of_two]), ({THREE}, [of_one]), (set(), []), ({ONE, TWO}, [of_one, of_two]):
        renderer.set_sid_visibility(in_sight)
        assert lines() == left, in_sight
    # ticked, with none of its screen levels ticked, a tube has no curve there
    for level, left in ((150.0, []), (SCREEN_V, [of_one, of_two])):
        renderer.set_ug2_visibility([level], 3.0)
        assert lines() == left, level
    # ... and there is none over another quantity
    renderer.render_curves(BOTH, CURVE_IA, CURVE_UA, SERIES, nominal_slopes=slopes)
    assert lines() == []


def test_its_name_lies_on_no_label_of_a_curve(renderer: PlotRenderer) -> None:
    """(all the curves end where the name of the line stands)"""
    plot = renderer.curves_plot
    plot.resize(700, 500)
    plot.getPlotItem().getViewBox().setRange(xRange=(0.0, 415.0), yRange=(0.0, 8.0), padding=0)
    plot.show()
    renderer.render_curves(BOTH, CURVE_GM, CURVE_UA, SERIES, nominal_slopes=[NominalSlope(4.0, frozenset({ONE}), "EL84")])
    renderer.on_curves.labels.lay_out()
    (name,) = [item.label for item in plot.getPlotItem().items if isinstance(item, pg.InfiniteLine) and hasattr(item, "label")]
    labels = renderer.on_curves.labels.shown()
    inner = name.sceneBoundingRect().adjusted(1, 4, -1, -4)
    assert labels and not any(inner.intersects(label.sceneBoundingRect().adjusted(1, 4, -1, -4)) for label in labels)
    renderer.on_curves.labels.keep_off(lambda: [])
    renderer.on_curves.labels.lay_out()
    assert any(inner.intersects(label.sceneBoundingRect().adjusted(1, 4, -1, -4)) for label in renderer.on_curves.labels.shown())
    plot.close()


# ── a tube with none of its screen levels ticked ──

def test_it_leaves_no_limits_and_no_zone(renderer: PlotRenderer) -> None:
    """Only 50 V ticked, an EL84 taken at 100 to 250 V had no curve on the plot, and its
    12 W, 65 mA and zone stood over the 6AC7."""
    tied = [dict(p, ug2=p["ua"]) for p in _family(TWO, 0.6)]
    zone = {"ua_min": 150.0, "ua_max": 200.0, "ug1_min": -8.0, "ug1_max": -6.0}
    renderer.render_plot_2d(_family(ONE, 1.0) + tied, SeriesShown(labels=SERIES.labels, ids=[ONE, TWO], following={TWO}),
                            limits=TubeLimits(places={ONE: EL84, TWO: ECC82}, chosen="EL84"), zone_rect=zone, zone_of=[ONE])

    def told() -> Tuple[Set[str], Set[bool]]:
        return ({name.toPlainText().split(PARTS_SEPARATOR)[-1] for name in renderer._limits.names()},
                {line.isVisible() for line in renderer._zone_lines})

    for levels, tubes, over_it in (([SCREEN_V], {"EL84", "ECC82", "EL84, ECC82"}, True), ([50.0], {"ECC82"}, False),
                                   ([50.0, SCREEN_V], {"EL84", "ECC82", "EL84, ECC82"}, True)):
        renderer.set_ug2_visibility(levels, 3.0)
        assert told() == (tubes, {over_it}), levels


def test_the_zone_of_a_scan_under_way_is_there_from_its_start(
        window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    """... over the curves of another tube left there, which it is no zone of."""
    one, other = _two_tubes(window)
    _select(window, one)
    window._on_compare_show_main_plot(_points(other.tube_type, ONE), {ONE: "left there"}, {})
    lines = window.plot_renderer._zone_lines
    assert len(lines) == 2 and not any(line.isVisible() for line in lines)
    monkeypatch.setattr(window.plot_mgr, "a_scan_goes_on", lambda: True)
    window.plot_mgr.render_2d_only()
    assert all(line.isVisible() for line in window.plot_renderer._zone_lines)


def test_and_that_of_the_next_run_goes_with_the_type_chosen(
        window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    """... be the two tubes alike: no field says then that anything has changed."""
    one, other = _two_tubes(window)
    _select(window, one)
    window._on_compare_show_main_plot(_points(one.tube_type, ONE), {ONE: "first"}, {})
    for fields in ("_fill_the_zone", "_fill_the_limits"):
        monkeypatch.setattr(window, fields, lambda _lamp: None)
    for chosen, there in ((one, True), (other, False), (one, True)):
        _select(window, chosen)
        assert {line.isVisible() for line in window.plot_renderer._zone_lines} == {there}, chosen.tube_type


# ── the stage of the amplifier panel ──

def _put_a_stage(renderer: PlotRenderer, of: Collection[int]) -> None:
    renderer._stage_of = (tuple(of), SCREEN_V)
    renderer._load_line_analysis = {
        "ua_0": 200.0, "ug1_0": -7.0, "ia_0": 24.0, "pt_pos": {"ua": 150.0, "ia": 30.0, "ug1": -6.0},
        "pt_neg": {"ua": 250.0, "ia": 18.0, "ug1": -8.0}}
    renderer._load_line_intersections = [
        {"ua": 150.0, "ug1": -6.0, "ia": 27.0}, {"ua": 200.0, "ug1": -7.0, "ia": 24.0}, {"ua": 250.0, "ug1": -8.0, "ia": 21.0}]
    renderer.draw_qpoint_all()


MAPS = {"Ia": (CURVE_IA, "render_contour"), "Gm": (CURVE_GM, "render_gm_rp"), "Pa": (CURVE_PA, "render_pa_map")}


@pytest.mark.parametrize("quantity, draw", MAPS.values(), ids=MAPS)
def test_a_stage_stands_on_the_map_of_its_tube(renderer: PlotRenderer, quantity: str, draw: str) -> None:
    def marked() -> bool:
        return bool(renderer._qpoint_items.get(quantity))

    getattr(renderer, draw)(_family(TWO, 0.6), lambda _points: SCREEN_V)
    _put_a_stage(renderer, of=(ONE, THREE))
    assert not marked()
    # the map goes over to the tube of the stage, to its model, and back
    for sid, there in (ONE, True), (TWO, False), (THREE, True):
        getattr(renderer, draw)(_family(sid, 1.0), lambda _points: SCREEN_V)
        assert marked() is there, sid
    # ... or the stage to that of the map
    getattr(renderer, draw)(_family(TWO, 0.6), lambda _points: SCREEN_V)
    _put_a_stage(renderer, of=(TWO,))
    assert marked()
    # (nobody has said whose it is: it is shown)
    _put_a_stage(renderer, of=())
    assert marked()


def _stands_over(renderer: PlotRenderer) -> Dict[str, bool]:
    return {name: bool(renderer._qpoint_items.get(name)) for name in ("transfer", "curves")}


def _faint(renderer: PlotRenderer) -> Dict[int, List[float]]:
    """The slices of each tube on Transfer whose curves are drawn faint."""
    of_slice = {item: ua for ua, items in renderer.on_transfer.by_anode.items() for item in items}
    return {sid: sorted({of_slice[item] for item in items if isinstance(item, pg.PlotDataItem) and item in of_slice
                         and item.opacity() == pytest.approx(TRANSFER_DIM_OPACITY)})
            for sid, items in renderer.on_transfer.by_series.items()}


def test_and_over_its_curves_while_they_are_in_sight(renderer: PlotRenderer) -> None:
    renderer.render_plot_2d(BOTH, SERIES)
    renderer.render_transfer(BOTH, SERIES)
    renderer.render_curves(BOTH, CURVE_IA, CURVE_UG1, SERIES)
    _put_a_stage(renderer, of=(ONE,))
    there, gone = {"transfer": True, "curves": True}, {"transfer": False, "curves": False}
    # the slices out of its swing are faint, those of the other tube are not
    out_of_the_swing = [50.0, 100.0, 300.0]
    assert _stands_over(renderer) == there and _faint(renderer) == {ONE: out_of_the_swing, TWO: []}
    renderer.set_sid_visibility({TWO})
    assert _stands_over(renderer) == gone and _faint(renderer) == {ONE: [], TWO: []}
    renderer.set_sid_visibility({ONE, TWO})
    assert _stands_over(renderer) == there and _faint(renderer) == {ONE: out_of_the_swing, TWO: []}
    # the level of its screen hidden, its curves are as well
    renderer.set_ug2_visibility([150.0], 3.0)
    assert _stands_over(renderer) == gone
    renderer.set_ug2_visibility([SCREEN_V], 3.0)
    # a plot drawn anew with that tube hidden is drawn without it
    renderer.set_sid_visibility({TWO})
    renderer.render_transfer(BOTH, SERIES)
    renderer.set_sid_visibility({TWO})
    assert not _stands_over(renderer)["transfer"]


def test_it_is_of_the_series_analysed_and_the_models_of_it(window: MainWindow) -> None:
    one, other = _two_tubes(window)
    window._on_compare_show_main_plot(
        _points(one.tube_type, ONE) + _points(other.tube_type, TWO), {ONE: "first", TWO: "second"}, {})
    source = window.amp_control_panel.source_combo
    window.load_line_cb.setChecked(True)
    for sid in (TWO, ONE):
        source.setCurrentIndex(source.findData(sid))
        window.amplifier.update()
        assert window.plot_renderer._stage_of == ((sid,), SCREEN_V)
    engine = AmplifierEngine()
    engine.set_data(BOTH, is_triode=False, series_models={5: None, 6: None, 7: None}, series_model_parents={5: ONE, 6: TWO, 7: ONE})
    for asked, whose in (ONE, {ONE, 5, 7}), (7, {ONE, 5, 7}), (TWO, {TWO, 6}):
        assert set(engine.series_of_the_tube(AmpParams(series_id=asked))) == whose
