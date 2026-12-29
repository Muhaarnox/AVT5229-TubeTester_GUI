"""A sweep at a swing draws only the points where the measured curves
hold that swing. Where they end before it — a scan ends its hot curves at
the anode dissipation — a method reads a smaller swing: the figures of
another stage, drawn among the others as the asked one (a load sweep at
±4 V read ±2 V past 5.4 kΩ: THD 18.3 → 10.5 %, and its "Max Pout" and
"min THD" stood on those loads). Such a point is no row; the sweep hands
its caller the reason (``SWEEP_SWING_HELD``), and the panel and the
load-sweep dialog say how many — apart from the points whose figures are
not to be trusted. So it is for a method that reads nothing there at all: a
gap in the curve without a word looks like a fault of the program.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock

import pytest

import pyqtgraph as pg
from PySide6.QtWidgets import QDialog, QLabel, QWidget

import lm19.amplifier.sweeps as sweeps
from app import ra_sweep_dialog
from app.amplifier_report import dist_error_html
from app.amplifier_tab import AmplifierTab
from app.ra_sweep_dialog import why_no_ra_sweep
from app.stage_text import left_out_reason, sweep_edge_mark
from i18n_setup import t
from lm19.amp_engine import (
    WARN_SWEEP_POINTS_LEFT_OUT, WARN_SWEEP_SWING_HELD, AmplifierEngine,
    AmpParams,
)
from lm19.amplifier import (
    PushPullLoadLine, ResistiveLoadLine, compute_distortion,
    compute_distortion_chebyshev, find_intersections, sweep_pp_amplitude,
    sweep_ra, sweep_ra_pp,
)
from lm19.amplifier.constants import (
    CIRCUIT_SE, HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, MIN_SWING_V, SWEEP_SWING_HELD,
    SWING_HOLD_TOLERANCE_V, UNTRUSTED_NOT_SOLVED,
)
from lm19.amplifier.pair_composite import _composite_half_swing
from lm19.amplifier.sweeps import _swing_held_from
from lm19.constants import SOURCE_MEASUREMENTS

pytestmark = pytest.mark.usefixtures("qapp")


# ── module local constants ──
# a three-halves-power triode: Ia = K (Ug1 + Ua/mu)^1.5 (mA, V)
K_MA = 0.3
MU = 8.0
UB = 250.0
UA_STEP_V = 10.0
UA_TOP_V = 400.0
LOWEST, HIGHEST, STEP = -32.0, 0.0, 2.0
# the scan ends each curve at this anode dissipation
PA_CUT_W = 1.5
MW_PER_W = 1000.0
BIAS = -20.0
SWING = 10.0
# the loads swept: the lightest do not hold the swing, the rest do
RA_PANEL = 10.0
RA_MIN, RA_MAX, STEPS = 2.0, 40.0, 20
# a swing beyond the widest by more than a level is read beside its voltage
HELD_BY_V = 2.0 * SWING_HOLD_TOLERANCE_V
# a pair of the uncut scan: at these biases and numbers of steps the last
# swing of the swing sweep, start + span × 1.0, stands an ulp above the
# widest swing of the composite
PAIR_RAA = 8.0
PAIR_SCENES = [(-25.1, 27), (-24.6, 40)]
PAIR_BIAS = -9.0
# at this swing the load sweep has its most power on its first drawn
# load and its least THD inside the drawn loads
EDGE_SWING = 4.0
# a load at which the stage has no figures on auto (the hot curves end
# before the line reaches them)
RA_NONE = 3.0


def _ia(ua: float, ug1: float) -> float:
    return K_MA * max(0.0, ug1 + ua / MU) ** 1.5


def _points(cut: bool = True) -> List[Dict]:
    """The scan; ``cut`` — each curve ended at the anode dissipation."""
    levels = int(round((HIGHEST - LOWEST) / STEP)) + 1
    points = []
    for j in range(levels):
        ug1 = LOWEST + STEP * j
        for i in range(int(UA_TOP_V / UA_STEP_V)):
            ua = UA_STEP_V * (i + 1)
            ia = _ia(ua, ug1)
            if not cut or ua * ia <= PA_CUT_W * MW_PER_W:
                points.append({"ua": ua, "ug1": ug1, "ia": ia,
                               "series_id": 0})
    return points


def _grid() -> List[float]:
    return [RA_MIN + (RA_MAX - RA_MIN) * i / (STEPS - 1)
            for i in range(STEPS)]


def _crossings(ra: float, cut: bool = True) -> List[Dict]:
    return find_intersections(_points(cut), ResistiveLoadLine(UB, ra),
                              ug1_bias=BIAS)


def _at(ra: float, swing: Optional[float] = SWING) -> Optional[Dict]:
    """The stage at one load, read directly (``swing`` None — auto)."""
    return compute_distortion(_crossings(ra), ug1_bias=BIAS,
                              half_swing=swing, ub=UB)


def _loads() -> Dict[str, List[float]]:
    """The loads of the grid by whether the curves hold the swing there: at
    one where they do not, a method reads a smaller swing or gives nothing."""
    kinds: Dict[str, List[float]] = {"held": [], "read": []}
    for ra in _grid():
        dist = _at(ra)
        read = dist is not None and not dist["manual_swing_clamped"]
        kinds["read" if read else "held"].append(ra)
    return kinds


def _engine() -> AmplifierEngine:
    """The engine with the scan of the scene."""
    engine = AmplifierEngine()
    engine.set_data(_points(), series_labels={}, srk=None, is_triode=True,
                    series_models=None)
    return engine


class TestTheLoadSweep:

    def test_the_scene_has_loads_of_both_kinds(self) -> None:
        kinds = _loads()
        assert len(kinds["held"]) >= 2 and len(kinds["read"]) >= 10

    def test_a_load_the_swing_is_held_at_is_no_row(self) -> None:
        out: List[str] = []
        rows = sweep_ra(_points(), UB, RA_MIN, RA_MAX, ug1_bias=BIAS,
                        half_swing=SWING, steps=STEPS, left_out=out)
        kinds = _loads()
        assert [row["ra"] for row in rows] == pytest.approx(kinds["read"])
        assert [row["thd"] for row in rows] == pytest.approx(
            [_at(ra)["thd"] for ra in kinds["read"]])
        assert out == [SWEEP_SWING_HELD] * len(kinds["held"])


class TestTheEngineSaysIt:

    @pytest.mark.parametrize("method", [HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV])
    def test_the_rows_and_the_count(self, method: str) -> None:
        engine = AmplifierEngine()
        engine.set_data(_points(), series_labels={}, srk=None,
                        is_triode=True, series_models=None)
        result = engine.analyze(AmpParams(
            circuit=CIRCUIT_SE, ub=UB, ra=RA_PANEL, ug1_bias=BIAS,
            half_swing=SWING, hd_method=method, series_id=0,
            sources=[SOURCE_MEASUREMENTS], pa_max=MW_PER_W,
            ra_steps=STEPS, ra_min_factor=RA_MIN / RA_PANEL,
            ra_max_factor=RA_MAX / RA_PANEL, ra_min_abs=RA_MIN / 2.0,
            ra_max_abs=RA_MAX * 2.0))
        source = result.per_source[SOURCE_MEASUREMENTS]
        kinds = _loads()
        assert [row["ra"] for row in source.sweep_ra] == pytest.approx(
            kinds["read"])
        held = [w for w in source.warnings
                if w["code"] == WARN_SWEEP_SWING_HELD]
        assert held == [{"code": WARN_SWEEP_SWING_HELD,
                         "n": len(kinds["held"])}]
        assert not [w for w in source.warnings
                    if w["code"] == WARN_SWEEP_POINTS_LEFT_OUT]


class _Plot(QWidget):
    """A plot widget that keeps nothing: the dialog is read by its
    labels."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__()

    def plot(self, *args: Any, **kwargs: Any) -> None:
        pass

    def setLabel(self, *args: Any, **kwargs: Any) -> None:
        pass

    def showGrid(self, *args: Any, **kwargs: Any) -> None:
        pass

    def getAxis(self, *args: Any, **kwargs: Any) -> Any:
        return MagicMock()

    def addLegend(self, *args: Any, **kwargs: Any) -> None:
        pass

    def addItem(self, *args: Any, **kwargs: Any) -> None:
        pass


def _dialog(monkeypatch: pytest.MonkeyPatch, rows: Optional[List[Dict]],
            left_out: List[str],
            params: Optional[AmpParams] = None) -> Dict[str, Any]:
    """The load-sweep dialog of the plot at the stage of the scene (or
    ``params``); the sweep answers ``rows`` and ``left_out`` when rows
    are given, else it runs."""
    seen: Dict[str, Any] = {"labels": [], "warning": None, "title": None}

    class _Dialog(QDialog):
        def exec(self) -> int:
            seen["labels"] = [w.text() for w in self.findChildren(QLabel)]
            seen["title"] = self.windowTitle()
            return 0

    def answered(*_args: Any, **kwargs: Any) -> List[Dict]:
        kwargs["left_out"].extend(left_out)
        return list(rows)

    if rows is not None:
        monkeypatch.setattr("lm19.amplifier.sweep_ra", answered)
    monkeypatch.setattr(ra_sweep_dialog, "QDialog", _Dialog)
    monkeypatch.setattr(ra_sweep_dialog.pg, "PlotWidget", _Plot)
    monkeypatch.setattr(ra_sweep_dialog.QMessageBox, "warning",
                        lambda parent, title, text: seen.update(warning=text))
    ra_sweep_dialog.show_ra_sweep(None, _points(), params or AmpParams(
        circuit=CIRCUIT_SE, ub=UB, ra=RA_PANEL, ug1_bias=BIAS,
        half_swing=SWING, series_id=0))
    return seen


def _missing(n: int, reason: str) -> str:
    """The line of the dialog of ``n`` loads left out for that reason."""
    return t("plot.Ra_sweep_loads_left_out", n=n, reason=left_out_reason(reason, t))


class TestTheDialogSaysIt:

    _ROWS = [{"ra": 8.0, "hd2": 1.0, "hd3": 0.5, "thd": 1.12,
              "pout_mw": 400.0, "half_swing": 4.0}]

    def test_the_loads_of_the_scene(self, monkeypatch) -> None:
        seen = _dialog(monkeypatch, None, [])
        counts = [n for n in range(1, STEPS * 5)
                  if _missing(n, SWEEP_SWING_HELD) in seen["labels"]]
        assert len(counts) == 1

    def test_each_reason_its_own_line(self, monkeypatch) -> None:
        seen = _dialog(monkeypatch, self._ROWS,
                       [SWEEP_SWING_HELD, UNTRUSTED_NOT_SOLVED,
                        SWEEP_SWING_HELD])
        assert _missing(2, SWEEP_SWING_HELD) in seen["labels"]
        assert _missing(1, UNTRUSTED_NOT_SOLVED) in seen["labels"]

    def test_a_held_swing_alone_is_no_figure_not_to_trust(
            self, monkeypatch) -> None:
        seen = _dialog(monkeypatch, self._ROWS * 100, [SWEEP_SWING_HELD])     # (the others have their rows)
        assert [label for label in seen["labels"] if label.startswith(
            _missing(1, UNTRUSTED_NOT_SOLVED)[:12])] == [_missing(1, SWEEP_SWING_HELD)]

    def test_every_load_held_says_so(self, monkeypatch) -> None:
        seen = _dialog(monkeypatch, [], [SWEEP_SWING_HELD] * 3)
        assert seen["warning"] == t(
            "msg.Ra_sweep_empty_on_curves",
            method=t("plot.Wl_method_5point"), reason=t(
                "msg.Ra_sweep_left_out",
                reasons=t("amp.left_out_swing_held")))

    def test_the_title_names_a_swing_set(self, monkeypatch) -> None:
        seen = _dialog(monkeypatch, None, [])
        assert t("plot.Ra_sweep_swing", swing=f"{SWING:.2f}") in (
            seen["title"])

    def test_on_auto_the_title_names_the_swing_of_the_stage(
            self, monkeypatch) -> None:
        """The swing the measured curves give at the load of the panel —
        on a model the panel may read another one, and the title is the
        only place that says which the rows were read at."""
        params = AmpParams(circuit=CIRCUIT_SE, ub=UB, ra=RA_PANEL,
                           ug1_bias=BIAS, half_swing=0.0, series_id=0)
        seen = _dialog(monkeypatch, None, [], params=params)
        own = _at(RA_PANEL, None)["half_swing"]
        assert own != SWING
        assert t("plot.Ra_sweep_swing", swing=f"{own:.2f}") in (
            seen["title"])


class TestAnUlpIsNoHeldSwing:
    """A swing set a hair wider than the crossings leave is read to its
    end, on along the last two of them: one tolerance
    (``SWING_HOLD_TOLERANCE_V``) for every method that holds a swing — the
    tester reads a level a few hundredths of a volt beside the voltage it
    was told. The pair compared strictly, and the last
    swing of its sweep — start + span × 1.0, an ulp above — was left out
    as held, with a warning of a swing the curves do not hold."""

    @staticmethod
    def _widest(crossings: List[Dict]) -> float:
        drives = sorted(point["ug1"] for point in crossings)
        return min(BIAS - drives[0], drives[-1] - BIAS)

    @pytest.mark.parametrize("reader", [compute_distortion,
                                        compute_distortion_chebyshev])
    def test_a_single_tube(self, reader: Any) -> None:
        crossings = _crossings(RA_PANEL, cut=False)
        widest = self._widest(crossings)
        above = reader(crossings, ug1_bias=BIAS, ub=UB,
                       half_swing=math.nextafter(widest, math.inf))
        assert above is not None
        assert above["manual_swing_clamped"] is False
        held = reader(crossings, ug1_bias=BIAS, ub=UB,
                      half_swing=widest + HELD_BY_V)
        assert held is not None and held["manual_swing_clamped"] is True

    @pytest.mark.parametrize("over, held", [
        (0.0, False), (0.5 * SWING_HOLD_TOLERANCE_V, False), (HELD_BY_V, True)])
    def test_the_composite_of_a_pair(self, over: float, held: bool) -> None:
        widest = 10.0
        swing, was_held = _composite_half_swing(
            BIAS - widest, BIAS + widest + 5.0, BIAS, widest + over)
        assert (swing, was_held) == (widest if held else widest + over, held)

    def test_a_swing_inside_the_composite_is_itself(self) -> None:
        assert _composite_half_swing(BIAS - 10.0, BIAS + 15.0, BIAS,
                                     6.0) == (6.0, False)

    @pytest.mark.parametrize("bias, steps", PAIR_SCENES)
    def test_the_top_of_the_swing_sweep_of_a_pair_stays(
            self, bias: float, steps: int) -> None:
        out: List[str] = []
        rows = sweep_pp_amplitude(_points(cut=False),
                                  PushPullLoadLine(UB, ra_aa=PAIR_RAA),
                                  bias, steps=steps, left_out=out)
        assert rows
        assert SWEEP_SWING_HELD not in out


class TestTheSwingOfTheStageIsHeld:
    """With the swing on auto, a load sweep reads every load at the swing
    the stage reads at its own load — not each load at the widest it
    allows, which drew rows of different stages as one curve (THD
    18.5 → 10.4 % where the curves stopped holding the wider swing)."""

    @staticmethod
    def _sweep(**kwargs: Any) -> Tuple[List[Dict], List[str]]:
        out: List[str] = []
        rows = sweep_ra(_points(), UB, RA_MIN, RA_MAX, ug1_bias=BIAS,
                        steps=STEPS, left_out=out, **kwargs)
        return rows, out

    def test_the_rows_are_those_of_the_swing_of_the_stage(self) -> None:
        own = _at(RA_PANEL, None)["half_swing"]
        auto, out_auto = self._sweep(half_swing=None, swing_at=RA_PANEL)
        held, out_held = self._sweep(half_swing=own)
        assert auto == held
        assert out_auto == out_held
        assert out_auto and set(out_auto) == {SWEEP_SWING_HELD}
        # every row says the swing it was read at
        assert [row["half_swing"] for row in auto] == pytest.approx(
            [own] * len(auto))

    def test_left_to_each_load_the_swings_mix(self) -> None:
        """The control: without the load of the stage every load reads
        its own widest swing — nothing is held, and more rows are drawn
        than a sweep at one swing has."""
        mixed, out = self._sweep(half_swing=None)
        held, _ = self._sweep(half_swing=None, swing_at=RA_PANEL)
        assert SWEEP_SWING_HELD not in out
        assert len(mixed) > len(held)

    def test_the_engine_holds_it(self) -> None:
        engine = AmplifierEngine()
        engine.set_data(_points(), series_labels={}, srk=None,
                        is_triode=True, series_models=None)
        result = engine.analyze(AmpParams(
            circuit=CIRCUIT_SE, ub=UB, ra=RA_PANEL, ug1_bias=BIAS,
            half_swing=0.0, hd_method=HD_METHOD_5POINT, series_id=0,
            sources=[SOURCE_MEASUREMENTS], pa_max=MW_PER_W,
            ra_steps=STEPS, ra_min_factor=RA_MIN / RA_PANEL,
            ra_max_factor=RA_MAX / RA_PANEL, ra_min_abs=RA_MIN / 2.0,
            ra_max_abs=RA_MAX * 2.0))
        source = result.per_source[SOURCE_MEASUREMENTS]
        held, out = self._sweep(half_swing=None, swing_at=RA_PANEL)
        assert [row["ra"] for row in source.sweep_ra] == pytest.approx(
            [row["ra"] for row in held])
        assert [w for w in source.warnings
                if w["code"] == WARN_SWEEP_SWING_HELD] == [
            {"code": WARN_SWEEP_SWING_HELD, "n": len(out)}]

    def test_the_pair_reads_its_swing_at_its_load(self, monkeypatch) -> None:
        calls: List[Tuple[float, Optional[float]]] = []
        real = sweeps.pp_distortion

        def spy(points: List[Dict], line: Any, bias: float,
                **kwargs: Any) -> Optional[Dict]:
            calls.append((line.ra_aa, kwargs.get("half_swing")))
            return real(points, line, bias, **kwargs)

        monkeypatch.setattr(sweeps, "pp_distortion", spy)
        sweep_ra_pp(_points(cut=False), UB, PAIR_RAA - 2.0, PAIR_RAA + 2.0,
                    PAIR_BIAS, half_swing=None, steps=3, swing_at=PAIR_RAA)
        own = real(_points(cut=False), PushPullLoadLine(UB, ra_aa=PAIR_RAA),
                   PAIR_BIAS, half_swing=None)["half_swing"]
        assert calls[0] == (PAIR_RAA, None)
        assert [swing for _raa, swing in calls[1:]] == pytest.approx(
            [own] * 3)

    @pytest.mark.parametrize("asked, held", [
        (None, True), (0.0, True), (MIN_SWING_V * 0.5, False),
        (MIN_SWING_V, False), (3.0, False)])
    def test_the_rule_reads_at_the_load_only_on_auto(
            self, asked: Optional[float], held: bool) -> None:
        reads: List[float] = []

        def read(ra: float) -> Dict:
            reads.append(ra)
            return {"half_swing": 7.5}

        swing = _swing_held_from(asked, RA_PANEL, read)
        assert swing == ((7.5 if held else asked), True)
        assert reads == ([RA_PANEL] if held else [])

    def test_the_plot_hands_the_load_on(self, monkeypatch) -> None:
        """The plot's load sweep (the dialog of a single tube) hands the
        load of the panel on to the sweep."""
        from lm19 import amplifier
        seen: Dict[str, Any] = {}

        def sweep(*args: Any, **kwargs: Any) -> List[Dict]:
            seen.update(kwargs)
            return []

        monkeypatch.setattr(amplifier, "sweep_ra", sweep)
        monkeypatch.setattr(ra_sweep_dialog.QMessageBox, "warning", lambda *_a: None)
        ra_sweep_dialog.show_ra_sweep(None, _points(), AmpParams(
            circuit=CIRCUIT_SE, ub=UB, ra=RA_PANEL, ug1_bias=BIAS, half_swing=None, series_id=0))
        assert seen["swing_at"] == RA_PANEL

    def test_without_the_load_each_load_its_own(self) -> None:
        """A caller that hands no load keeps each load at its own widest
        swing (the sweeps of the tests and of the amplitude)."""
        assert _swing_held_from(None, None, lambda ra: {"half_swing": 7.5}
                                ) == (None, True)

    def test_a_stage_without_figures_at_its_load_has_no_swing(self) -> None:
        assert _swing_held_from(None, RA_PANEL, lambda ra: None) == (
            None, False)


class TestAStageWithoutFiguresAtItsLoad:
    """On auto, a stage with no figures at its own load has no swing to
    hold: the load sweep has no rows, and the reason is the one the stage
    gives at its load. Left to each load's own widest swing, the sweep
    drew rows of different stages again (18.1 → 9.9 %) and said so only
    in the log."""

    def test_the_scene(self) -> None:
        assert _at(RA_NONE, None) is None
        assert _at(RA_PANEL, None) is not None

    def test_the_sweeps_have_no_rows(self) -> None:
        out: List[str] = []
        assert sweep_ra(_points(), UB, RA_MIN, RA_MAX, ug1_bias=BIAS,
                        half_swing=None, steps=STEPS, left_out=out,
                        swing_at=RA_NONE) == []
        assert out == []

    def test_nor_does_the_pair(self, monkeypatch) -> None:
        """The twin: a pair with no figures at its own Ra_aa."""
        real = sweeps.pp_distortion
        asked: List[float] = []

        def none_at_its_load(points: List[Dict], line: Any, bias: float,
                             **kwargs: Any) -> Optional[Dict]:
            asked.append(line.ra_aa)
            if line.ra_aa == PAIR_RAA and kwargs.get("half_swing") is None:
                return None
            return real(points, line, bias, **kwargs)

        monkeypatch.setattr(sweeps, "pp_distortion", none_at_its_load)
        out: List[str] = []
        assert sweep_ra_pp(_points(cut=False), UB, PAIR_RAA - 2.0,
                           PAIR_RAA + 2.0, PAIR_BIAS, half_swing=None,
                           steps=3, left_out=out, swing_at=PAIR_RAA) == []
        assert asked == [PAIR_RAA]
        assert out == []

    def test_a_swing_set_still_sweeps(self) -> None:
        rows = sweep_ra(_points(), UB, RA_MIN, RA_MAX, ug1_bias=BIAS,
                        half_swing=SWING, steps=STEPS, swing_at=RA_NONE)
        assert rows

    def test_the_engine(self) -> None:
        def analysed(swing: float) -> Any:
            engine = AmplifierEngine()
            engine.set_data(_points(), series_labels={}, srk=None,
                            is_triode=True, series_models=None)
            return engine.analyze(AmpParams(
                circuit=CIRCUIT_SE, ub=UB, ra=RA_NONE, ug1_bias=BIAS,
                half_swing=swing, hd_method=HD_METHOD_5POINT, series_id=0,
                sources=[SOURCE_MEASUREMENTS], pa_max=MW_PER_W,
                ra_steps=STEPS, ra_min_factor=RA_MIN / RA_NONE,
                ra_max_factor=RA_MAX / RA_NONE, ra_min_abs=RA_MIN / 2.0,
                ra_max_abs=RA_MAX * 2.0)).per_source[SOURCE_MEASUREMENTS]

        auto = analysed(0.0)
        assert auto.dist is None
        assert auto.sweep_ra == []
        assert analysed(SWING).sweep_ra

    def test_the_dialog_says_the_reason_of_the_stage(self,
                                                     monkeypatch) -> None:
        params = AmpParams(circuit=CIRCUIT_SE, ub=UB, ra=RA_NONE,
                           ug1_bias=BIAS, half_swing=0.0, series_id=0)
        seen = _dialog(monkeypatch, None, [], params=params)
        assert seen["warning"] == t(
            "msg.Ra_sweep_empty_on_curves",
            method=t("plot.Wl_method_5point"),
            reason=why_no_ra_sweep(
                params, _points(), None, None, []))
        assert t("amp.left_out_swing_held") not in seen["warning"]
        # the measured curves give the panel's own words at that load
        sr = _engine().analyze(dataclasses.replace(
            params, sources=[SOURCE_MEASUREMENTS])).per_source[
                SOURCE_MEASUREMENTS]
        assert sr.dist is None and sr.dist_error_params
        assert seen["warning"].endswith(
            dist_error_html(sr.dist_error, sr.dist_error_params))


class TestAnExtremeAtTheEndSaysSo:
    """The least THD and the most power of a sweep standing on its first
    or last drawn row are no extremes found: the curve may go on past
    them — the swept range ends there, or the points beyond were left
    out. The plot, the dialog and "Optimize Ra" say so."""

    ROWS = [{"ra": 2.0}, {"ra": 4.0}, {"ra": 6.0}]

    @pytest.mark.parametrize("index, edge", [(0, True), (1, False),
                                             (2, True)])
    def test_the_mark(self, index: int, edge: bool) -> None:
        mark = sweep_edge_mark(self.ROWS, self.ROWS[index], "ra", t)
        assert mark == (t("amp.sweep_extreme_at_edge") if edge else "")

    @pytest.mark.parametrize("swing, least, most", [
        (EDGE_SWING, False, True), (SWING, True, True)])
    def test_the_notes_of_the_load_plot(self, swing: float, least: bool,
                                        most: bool) -> None:
        engine = AmplifierEngine()
        engine.set_data(_points(), series_labels={}, srk=None,
                        is_triode=True, series_models=None)
        result = engine.analyze(AmpParams(
            circuit=CIRCUIT_SE, ub=UB, ra=RA_PANEL, ug1_bias=BIAS,
            half_swing=swing, hd_method=HD_METHOD_5POINT, series_id=0,
            sources=[SOURCE_MEASUREMENTS], pa_max=MW_PER_W,
            ra_steps=STEPS, ra_min_factor=RA_MIN / RA_PANEL,
            ra_max_factor=RA_MAX / RA_PANEL, ra_min_abs=RA_MIN / 2.0,
            ra_max_abs=RA_MAX * 2.0))
        rows = result.per_source[SOURCE_MEASUREMENTS].sweep_ra
        ends = (rows[0]["ra"], rows[-1]["ra"])
        # the scene: where its extremes stand
        assert (min(rows, key=lambda row: row["thd"])["ra"] in ends) is least
        assert (max(rows, key=lambda row: row["pout_mw"])["ra"]
                in ends) is most
        tab = AmplifierTab()
        try:
            tab.render(result)
            notes = [item.textItem.toPlainText()
                     for item in tab.hd_ra_plot.getPlotItem().items
                     if isinstance(item, pg.TextItem)]
        finally:
            tab.deleteLater()
        mark = t("amp.sweep_extreme_at_edge")
        note_least = next(n for n in notes if n.startswith("min THD"))
        note_most = next(n for n in notes if n.startswith("max Pout"))
        assert (mark in note_least) is least
        assert (mark in note_most) is most
