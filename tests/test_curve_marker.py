"""Tests for CurveMarker snap-to-curve interpolation and CurveData builders."""


import dataclasses

import numpy as np
import pytest

from app.curve_marker import CurveMarker
from lm19.curve_data import CurveData, build_compare_curves

pytestmark = pytest.mark.usefixtures("qapp")


_THREE = ([50, 100, 200], [5, 10, 20])


@pytest.mark.parametrize("xs, ys, at, read", [
    ([0, 100, 200], [0, 10, 20], 100, 10.0),
    (*_THREE, 50, 5.0), (*_THREE, 200, 20.0),
    ([0, 100, 200, 300], [0, 10, 20, 30], 75, 7.5),
    ([0, 1, 2, 3], [0, 1, 4, 9], 1.5, 2.5),
    ([-4.0, -3.0, -2.0, -1.0, 0.0], [0, 2, 5, 10, 18], -2.5, 3.5),
    ([0, 100, 200], [5, 5, 5], 150, 5.0),
    (*_THREE, 49.9, None), (*_THREE, 200.1, None),
    ([100], [10], 100, None), ([], [], 0, None),
], ids=["at a point", "at the first", "at the last", "three quarters on",
        "by its two neighbours", "over grid voltages", "a flat curve",
        "before it", "past it", "a curve of one point", "no curve"])
def test_a_curve_between_its_points(xs, ys, at, read):
    """The marker reads a curve on the straight line between its two
    neighbours, and nothing outside what was measured."""
    curve = CurveData(x=np.array(xs, dtype=float), y=np.array(ys, dtype=float))
    value = CurveMarker._interp_y(curve, at)
    assert (value is None) if read is None else value == pytest.approx(read)


class TestCurveDataBuilders:
    """Curve-grouping builders in ``lm19.plotting.grouping``."""

    def test_build_curves_2d_triode(self):
        """Build 2D curves for triode: group by Ug1 only."""
        from lm19.plotting.grouping import build_curves_2d
        points = [
            {"ua": 100, "ia": 5.0, "ug1": -1.0, "ug2": 0},
            {"ua": 200, "ia": 10.0, "ug1": -1.0, "ug2": 0},
            {"ua": 100, "ia": 3.0, "ug1": -2.0, "ug2": 0},
            {"ua": 200, "ia": 6.0, "ug1": -2.0, "ug2": 0},
        ]
        curves = build_curves_2d(points, track_sids={0})
        assert len(curves) == 2
        for c in curves:
            assert len(c.x) == 2
            assert c.x[0] < c.x[1]
            assert "Ug1" in c.extra

    def test_build_curves_2d_pentode(self):
        """Build 2D curves for pentode: group by (Ug1, Ug2)."""
        from lm19.plotting.grouping import build_curves_2d
        points = [
            {"ua": 100, "ia": 5.0, "ug1": -1.0, "ug2": 250},
            {"ua": 200, "ia": 10.0, "ug1": -1.0, "ug2": 250},
            {"ua": 100, "ia": 4.0, "ug1": -1.0, "ug2": 200},
            {"ua": 200, "ia": 8.0, "ug1": -1.0, "ug2": 200},
        ]
        curves = build_curves_2d(points)
        assert len(curves) == 2
        ug2_values = set()
        for c in curves:
            assert "Ug2" in c.extra
            ug2_values.add(float(c.extra["Ug2"][0]))
        assert ug2_values == {200.0, 250.0}

    def test_build_curves_2d_ug2_track(self):
        """With track_sids containing the series, Ug2 is ignored in grouping."""
        from lm19.plotting.grouping import build_curves_2d
        points = [
            {"ua": 100, "ia": 5.0, "ug1": -1.0, "ug2": 100},
            {"ua": 200, "ia": 10.0, "ug1": -1.0, "ug2": 200},
        ]
        curves = build_curves_2d(points, track_sids={0})
        assert len(curves) == 1
        assert "Ug2" not in curves[0].label

    def test_build_curves_2d_series(self):
        """Points with series_id are grouped separately."""
        from lm19.plotting.grouping import build_curves_2d
        points = [
            {"ua": 100, "ia": 5.0, "ug1": -1.0, "ug2": 0},
            {"ua": 200, "ia": 10.0, "ug1": -1.0, "ug2": 0},
            {"ua": 100, "ia": 4.5, "ug1": -1.0, "ug2": 0,
             "series_id": "s1", "lamp_type": "ECC83", "lamp_id": "001"},
            {"ua": 200, "ia": 9.5, "ug1": -1.0, "ug2": 0,
             "series_id": "s1", "lamp_type": "ECC83", "lamp_id": "001"},
        ]
        curves = build_curves_2d(points, track_sids={0, "s1"})
        assert len(curves) == 2
        labels = " ".join(c.label for c in curves)
        assert "ECC83" in labels

    def test_build_curves_2d_empty(self):
        from lm19.plotting.grouping import build_curves_2d
        curves = build_curves_2d([])
        assert curves == []

    def test_build_curves_2d_single_point_filtered(self):
        """Curves with < 2 points are filtered out."""
        from lm19.plotting.grouping import build_curves_2d
        points = [{"ua": 100, "ia": 5.0, "ug1": -1.0, "ug2": 0}]
        curves = build_curves_2d(points, track_sids={0})
        assert len(curves) == 0


class TestCurveDataBuildersExtended:
    """Extended tests for curve builders: pentode transfer, Ig2 edges, missing fields."""

    def test_build_curves_2d_missing_ug2_defaults_zero(self):
        """Points without ug2 field default to 0 in pentode mode."""
        from lm19.plotting.grouping import build_curves_2d
        points = [
            {"ua": 100, "ia": 5.0, "ug1": -1.0},
            {"ua": 200, "ia": 10.0, "ug1": -1.0},
        ]
        curves = build_curves_2d(points)
        assert len(curves) == 1

    def test_build_curves_2d_missing_ug1_defaults_zero(self):
        """Points without ug1 field default to 0."""
        from lm19.plotting.grouping import build_curves_2d
        points = [
            {"ua": 100, "ia": 5.0},
            {"ua": 200, "ia": 10.0},
        ]
        curves = build_curves_2d(points, track_sids={0})
        assert len(curves) == 1
        assert float(curves[0].extra["Ug1"][0]) == pytest.approx(0.0)


class TestBuildCompareCurves:
    """Test build_compare_curves standalone function."""

    def test_basic_grouping(self):
        """Group by (lamp_type, lamp_id, ug1, ug2)."""
        from lm19.curve_data import build_compare_curves
        points = [
            {"ua": 100, "ia": 5.0, "ug1": -1.0, "ug2": 0,
             "lamp_type": "ECC83", "lamp_id": "001"},
            {"ua": 200, "ia": 10.0, "ug1": -1.0, "ug2": 0,
             "lamp_type": "ECC83", "lamp_id": "001"},
            {"ua": 100, "ia": 4.0, "ug1": -2.0, "ug2": 0,
             "lamp_type": "ECC83", "lamp_id": "001"},
            {"ua": 200, "ia": 8.0, "ug1": -2.0, "ug2": 0,
             "lamp_type": "ECC83", "lamp_id": "001"},
        ]
        curves = build_compare_curves(points)
        assert len(curves) == 2  # Two Ug1 values
        for c in curves:
            assert len(c.x) == 2
            assert "ECC83/001" in c.label

    def test_multiple_lamps(self):
        """Different lamps produce separate curves even at same Ug1."""
        from lm19.curve_data import build_compare_curves
        points = [
            {"ua": 100, "ia": 5.0, "ug1": -1.0, "ug2": 0,
             "lamp_type": "ECC83", "lamp_id": "001"},
            {"ua": 200, "ia": 10.0, "ug1": -1.0, "ug2": 0,
             "lamp_type": "ECC83", "lamp_id": "001"},
            {"ua": 100, "ia": 4.5, "ug1": -1.0, "ug2": 0,
             "lamp_type": "ECC83", "lamp_id": "002"},
            {"ua": 200, "ia": 9.0, "ug1": -1.0, "ug2": 0,
             "lamp_type": "ECC83", "lamp_id": "002"},
        ]
        curves = build_compare_curves(points)
        assert len(curves) == 2  # Two lamps
        labels = " ".join(c.label for c in curves)
        assert "ECC83/001" in labels
        assert "ECC83/002" in labels

    def test_pentode_ug2_grouping(self):
        """Pentode: different Ug2 values create separate curves with Ug2 in extra."""
        from lm19.curve_data import build_compare_curves
        points = [
            {"ua": 100, "ia": 5.0, "ug1": -1.0, "ug2": 250,
             "lamp_type": "EL34", "lamp_id": "001"},
            {"ua": 200, "ia": 10.0, "ug1": -1.0, "ug2": 250,
             "lamp_type": "EL34", "lamp_id": "001"},
            {"ua": 100, "ia": 4.0, "ug1": -1.0, "ug2": 200,
             "lamp_type": "EL34", "lamp_id": "001"},
            {"ua": 200, "ia": 8.0, "ug1": -1.0, "ug2": 200,
             "lamp_type": "EL34", "lamp_id": "001"},
        ]
        curves = build_compare_curves(points)
        assert len(curves) == 2
        # Ug2 now in extra arrays, not in label
        ug2_values = set()
        for c in curves:
            assert "Ug2" in c.extra
            ug2_values.add(float(c.extra["Ug2"][0]))
        assert ug2_values == {200.0, 250.0}

    @pytest.mark.parametrize("ends_at", [400.0, 300.0], ids=["all the way", "at the end of its supply"])
    def test_a_screen_that_goes_with_the_anode_parts_no_curves(self, ends_at):
        """Twenty volts over an anode taken to 300 V: the last two readings
        have the screen where its supply ends, and no curve had a tooltip."""
        points = [{"ua": float(ua), "ug1": ug1, "ug2": min(ua + 20.0, ends_at), "ia": 0.1 * ua, "lamp_id": "x"}
                  for ug1 in (-8.0, -4.0) for ua in range(100, 301, 20)]
        curves = build_compare_curves(points)
        assert [len(curve.x) for curve in curves] == [11, 11]

    @pytest.mark.parametrize("followed", [True, False])
    def test_the_record_of_the_run_comes_before_its_voltages(self, followed):
        points = [{"ua": float(ua), "ug1": -8.0, "ug2": ug2, "ia": 0.1 * ua, "_is_track": followed}
                  for ug2 in (200.0, 250.0) for ua in (100, 200, 300)]
        assert len(build_compare_curves(points)) == (1 if followed else 2)

    def test_empty(self):
        from lm19.curve_data import build_compare_curves
        assert build_compare_curves([]) == []

    def test_single_point_filtered(self):
        from lm19.curve_data import build_compare_curves
        points = [
            {"ua": 100, "ia": 5.0, "ug1": -1.0, "ug2": 0,
             "lamp_type": "ECC83", "lamp_id": "001"},
        ]
        assert len(build_compare_curves(points)) == 0

    def test_no_lamp_type(self):
        """Points without lamp_type still produce curves."""
        from lm19.curve_data import build_compare_curves
        points = [
            {"ua": 100, "ia": 5.0, "ug1": -1.0, "ug2": 0, "lamp_id": "x"},
            {"ua": 200, "ia": 10.0, "ug1": -1.0, "ug2": 0, "lamp_id": "x"},
        ]
        curves = build_compare_curves(points)
        assert len(curves) == 1
        # Label should contain lamp_id when lamp_type is empty
        assert "x" in curves[0].label

    def test_same_lamp_id_different_entry(self):
        """Two physical lamps with same lamp_type+lamp_id but different _entry_idx."""
        from lm19.curve_data import build_compare_curves
        points = [
            {"ua": 100, "ia": 5.0, "ug1": -1.0, "ug2": 0,
             "lamp_type": "ECC83", "lamp_id": "001",
             "_entry_idx": 0, "_entry_name": "Tube A"},
            {"ua": 200, "ia": 10.0, "ug1": -1.0, "ug2": 0,
             "lamp_type": "ECC83", "lamp_id": "001",
             "_entry_idx": 0, "_entry_name": "Tube A"},
            {"ua": 100, "ia": 4.5, "ug1": -1.0, "ug2": 0,
             "lamp_type": "ECC83", "lamp_id": "001",
             "_entry_idx": 1, "_entry_name": "Tube B"},
            {"ua": 200, "ia": 9.0, "ug1": -1.0, "ug2": 0,
             "lamp_type": "ECC83", "lamp_id": "001",
             "_entry_idx": 1, "_entry_name": "Tube B"},
        ]
        curves = build_compare_curves(points)
        assert len(curves) == 2
        labels = " ".join(c.label for c in curves)
        assert "Tube A" in labels
        assert "Tube B" in labels

    def test_mixed_track_and_sweep(self):
        """Mix of track-mode (ug2 varies) and sweep-mode entries.

        Entry 0: triode-connected (ug2 tracks ua) — one Ug1, varying Ug2.
        Entry 1: pentode sweep — one Ug1, fixed Ug2.
        Both must produce curves (per-entry detection).
        """
        from lm19.curve_data import build_compare_curves
        # Entry 0: ug2 tracks ua (triode-connected pentode)
        track_pts = [
            {"ua": ua, "ia": ua * 0.05, "ug1": -5.0, "ug2": float(ua),
             "lamp_type": "6P18P", "lamp_id": "L1",
             "_entry_idx": 0, "_entry_name": "Triode"}
            for ua in range(50, 250, 25)
        ]
        # Entry 1: fixed ug2=250
        sweep_pts = [
            {"ua": ua, "ia": ua * 0.04, "ug1": -5.0, "ug2": 250.0,
             "lamp_type": "6P18P", "lamp_id": "L1",
             "_entry_idx": 1, "_entry_name": "Pentode"}
            for ua in range(50, 250, 25)
        ]
        curves = build_compare_curves(track_pts + sweep_pts)
        # Must get at least 2 curves: one from each entry
        assert len(curves) >= 2
        labels = " ".join(c.label for c in curves)
        assert "Triode" in labels
        assert "Pentode" in labels


class TestCurveDataIntegrity:
    """Test CurveData dataclass."""

    def test_every_builder_puts_the_points_of_a_curve_in_order(self):
        """The marker interpolates along a curve, which needs a rising x:
        whatever order the points come in, every builder puts them in
        order and keeps each reading with its own abscissa."""
        from lm19.curve_data import build_compare_curves
        along_ua = [{"ua": ua, "ug1": -2.0, "ug2": 0.0, "ia": 0.04 * ua,
                     "ig2": 0.004 * ua} for ua in (200.0, 50.0, 150.0, 100.0)]
        built = [
            (build_curves_2d(along_ua, track_sids={0}), along_ua, "ua", "ia"),
            (build_compare_curves([{**p, "_entry_idx": 0} for p in along_ua]),
             along_ua, "ua", "ia"),
        ]
        for curves, points, x_key, y_key in built:
            assert len(curves) == 1, x_key
            in_order = sorted(points, key=lambda p: p[x_key])
            assert list(curves[0].x) == [p[x_key] for p in in_order]
            assert list(curves[0].y) == [p[y_key] for p in in_order]


# ── the marker on a plot: which curve it takes, what a click does ──

from types import SimpleNamespace
from typing import List

import pyqtgraph as pg
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QApplication

from lm19.label_formats import MINUS_SIGN, format_label
from lm19.plotting.grouping import build_curves_2d

# three curves of anode current at 20, 50 and 80 mA from 100 V to 300 V,
# and one that ends at 200 V at 60 mA
_LEVELS = (20.0, 50.0, 80.0)


def _flat(level: float, x_from: float = 100.0, x_to: float = 300.0) -> CurveData:
    return CurveData(x=np.array([x_from, x_to]), y=np.array([level, level]),
                     label=f"{level:g} mA")


@pytest.fixture
def marker():
    plot = pg.PlotWidget()
    plot.resize(500, 400)
    plot.getPlotItem().getViewBox().setRange(xRange=(0.0, 400.0), yRange=(0.0, 100.0),
                                             padding=0)
    plot.show()
    QApplication.processEvents()
    made = CurveMarker(plot)
    made.set_curves([_flat(level) for level in _LEVELS] + [_flat(60.0, 100.0, 200.0)])
    yield made
    plot.close()


def _scene(marker, x: float, y: float):
    return marker._plot.getPlotItem().vb.mapViewToScene(QPointF(x, y))


def _move(marker, x: float, y: float) -> None:
    marker._on_mouse_move([_scene(marker, x, y)])


def _click(marker, x: float, y: float, button=Qt.MouseButton.LeftButton) -> None:
    where = _scene(marker, x, y)
    marker._on_mouse_click(SimpleNamespace(button=lambda: button, scenePos=lambda: where))


class TestWhichCurveTheMarkerTakes:

    @pytest.mark.parametrize("y, taken", [(45.0, 1), (72.0, 2), (5.0, 0)])
    def test_the_one_nearest_above_or_below_the_mouse(self, marker, y, taken) -> None:
        assert marker._find_nearest_curve(150.0, y) == taken

    def test_beyond_every_curve_the_nearest_end(self, marker) -> None:
        """At 350 V no curve reaches: the end of the 50 mA one is nearest."""
        assert marker._find_nearest_curve(350.0, 52.0) == 1

    def test_a_curve_that_ends_is_not_taken_where_it_does_not_reach(self, marker) -> None:
        """At 250 V the curve of 60 mA has ended at 200 V: the one of 50 mA,
        under the mouse, is taken, not the end of the other."""
        assert marker._find_nearest_curve(250.0, 58.0) == 1


class TestTheWordsOfTheMarker:
    """... by which the screen is judged: a wrong figure there is read as the
    state of the tube."""

    PENTODE = [{"ua": ua, "ug1": -7.3, "ug2": 250.0, "ia": 40.0 + ua / 50.0, "ig2": ig2}
               for ua, ig2 in ((150.0, 7.5), (200.0, 6.5), (250.0, 5.5), (300.0, 5.0))]

    def test_between_two_points_of_a_pentode(self, marker) -> None:
        """At 225 V: 44.5 mA and, halfway from 6.5 to 5.5, 6 mA of the screen."""
        marker.set_curves(build_curves_2d(self.PENTODE))
        _move(marker, 225.0, 45.0)
        said = marker.mark.tooltip.text()
        for figure in ("225", "44.5", f"{MINUS_SIGN}7.3", "6.00", format_label("pa", 10.0125), format_label("pg2", 1.5)):
            assert figure in said, (figure, said)

    def test_a_name_is_read_as_it_is_written(self, marker) -> None:
        curve = dataclasses.replace(build_curves_2d(self.PENTODE)[0], label="L1 <2> Ua<200")
        marker.set_curves([curve])
        _move(marker, 225.0, 45.0)
        assert "<b>L1 &lt;2&gt; Ua&lt;200</b>" in marker.mark.tooltip.text()

    def test_a_triode_has_no_screen_to_speak_of(self, marker) -> None:
        marker.set_curves(build_curves_2d([dict(point, ug2=0.0, ig2=0.0) for point in self.PENTODE]))
        _move(marker, 225.0, 45.0)
        assert format_label("pa", 10.0125) in marker.mark.tooltip.text()
        assert "Pg2" not in marker.mark.tooltip.text()


class TestTheNextCurveAtOnePlace:

    @pytest.mark.parametrize("now, then", [(1, 3), (3, 2), (2, 0), (0, 1)],
                             ids=["nearest", "second", "third", "back to the first"])
    def test_by_their_distance_from_the_mouse(self, marker, now, then) -> None:
        """At 150 V, 52 mA: 50 mA, 60 mA, 80 mA, 20 mA, and round again."""
        assert marker._find_next_curve(150.0, 52.0, now) == then

    def test_where_none_reaches_none(self, marker) -> None:
        assert marker._find_next_curve(350.0, 52.0, 1) == -1


class TestAClickOnThePlot:

    def test_near_the_curve_it_locks_it_and_the_marker_slides_on_it(self, marker) -> None:
        _move(marker, 150.0, 47.0)
        _click(marker, 150.0, 47.0)
        assert (marker._locked, marker._current_curve_idx) == (True, 1)
        _move(marker, 250.0, 75.0)          # the mouse goes near another curve
        assert marker._current_curve_idx == 1
        assert marker.mark.horizontal.value() == pytest.approx(50.0)

    def test_far_from_it_nothing_is_locked(self, marker) -> None:
        _move(marker, 150.0, 47.0)
        _click(marker, 150.0, 35.0)
        assert marker._locked is False

    def test_again_on_the_locked_curve_it_walks_to_the_next(self, marker) -> None:
        _move(marker, 150.0, 51.0)
        _click(marker, 150.0, 51.0)
        _click(marker, 150.0, 51.0)
        assert (marker._locked, marker._current_curve_idx) == (True, 3)
        assert marker.mark.horizontal.value() == pytest.approx(60.0)

    def test_where_the_locked_curve_is_alone_it_lets_go(self, marker) -> None:
        """At 250 V only one curve of the two near the mouse goes on."""
        marker.set_curves([_flat(50.0), _flat(60.0, 100.0, 200.0)])
        _move(marker, 250.0, 51.0)
        _click(marker, 250.0, 51.0)
        assert marker._locked is True
        _click(marker, 250.0, 51.0)
        assert marker._locked is False

    def test_away_from_the_locked_curve_it_lets_go(self, marker) -> None:
        _move(marker, 150.0, 51.0)
        _click(marker, 150.0, 51.0)
        _click(marker, 150.0, 35.0)
        assert marker._locked is False

    def test_of_another_button_does_nothing(self, marker) -> None:
        _move(marker, 150.0, 51.0)
        _click(marker, 150.0, 51.0, button=Qt.MouseButton.RightButton)
        assert marker._locked is False


class TestTheMarkOnThePlot:

    @staticmethod
    def _seen(marker) -> List[bool]:
        """The two lines, the dot, the hint."""
        mark, scene = marker.mark, marker._plot.scene()
        return [*(item.scene() is scene and item.isVisible()
                  for item in (mark.vertical, mark.horizontal, mark.dot)), not mark.tooltip.isHidden()]

    def test_it_leaves_with_its_hint(self, marker) -> None:
        assert self._seen(marker) == [False] * 4
        _move(marker, 150.0, 51.0)
        assert self._seen(marker) == [True] * 4
        marker._on_mouse_move([QPointF(-50.0, -50.0)])      # (past the plot)
        assert self._seen(marker) == [False] * 4

    def test_it_is_put_back_on_a_plot_that_was_cleared(self, marker) -> None:
        marker._plot.clear()
        marker.reattach()
        marker.set_curves([_flat(50.0)])
        _move(marker, 150.0, 51.0)
        assert self._seen(marker) == [True] * 4
