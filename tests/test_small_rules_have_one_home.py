"""Rules of a line or two that stood in many modules, each with a copy of its
own. The copies drifted: a name of a file, a hint that ran off the plot, a
limit of the tester. Each has one home now; what is checked here is the rule
itself, and that nobody writes it down again.
"""
from __future__ import annotations

import ast
import re
from typing import Dict, List, Set, Tuple
from unittest.mock import MagicMock

import numpy as np
import pyqtgraph as pg
import pytest

from app import report_sections
from app.amplifier_tab import AmplifierTab
from app.curve_marker import CurveMarker
from app.heatmap_marker import HeatmapMarker
from app.plot_tooltip import PlotTooltip
from app.plotting.overlays import power_hyperbola
from lm19.amplifier import TubeScreen
from lm19.curve_data import CurveData
from lm19 import health_refs
from lm19.health_measurements import list_health_entries, save_health_measurement
from lm19.io_utils import stored_name, subcircuit_name
from lm19.measurements import save_measurement
from lm19.optimizer import OptPoint
from lm19.scan.transition import screen_behind
from lm19.tube_reference import count_user_records, user_scan_files
from tests import _source_cache
from tests._fixtures import calls_of

PROGRAM = ("app", "lm19")


def _where(pattern: str, *folders: str) -> Dict[str, List[int]]:
    """The lines of the program the pattern is on, by file."""
    found: Dict[str, List[int]] = {}
    for rel in _source_cache.files(*(folders or PROGRAM)):
        lines = [number for number, line in enumerate(_source_cache.source(rel).splitlines(), 1)
                 if re.search(pattern, line)]
        if lines:
            found[rel] = lines
    return found


class TestTheNamesOfFiles:

    @pytest.mark.parametrize("name, stored", [
        ("EL84", "EL84"), ("6\u041f1\u041f \u0415\u0412", "6_1_"), ("test/bad:name", "test_bad_name"),
        ("2026-12-23T10:00:00", "2026-12-23T10_00_00"), ("  ", "unknown"), (None, "None"), (7, "7"),
        ("..", "unknown"), (".", "unknown"), ("../EL84", ".._EL84"), ("No. 7", "No._7")])
    def test_of_the_stores(self, name: object, stored: str) -> None:
        """Files kept for years are found by them, and none is put out of the store."""
        assert stored_name(name) == stored

    @pytest.mark.parametrize("tube, called", [
        ("EL84", "EL84"), ("6N2P-EV", "6N2P_EV"), ("ECC83/12AX7", "ECC83_12AX7"), ("GU-29 half", "GU_29_half")])
    def test_of_a_subcircuit(self, tube: str, called: str) -> None:
        assert subcircuit_name(tube) == called

    @pytest.mark.parametrize("tube", ["6\u041f1\u041f", "7591/A", "EL84: mine"])
    def test_a_record_is_looked_for_where_it_was_put(self, tube: str) -> None:
        record = {"timestamp": "2026-12-23T10:00:00", "name": "one", "points": []}
        scan, health = save_measurement(tube, "L1", dict(record)), save_health_measurement(tube, "L1", dict(record))
        assert scan.parent.name == health.parent.name == stored_name(tube)
        assert count_user_records([tube]) == {tube: (1, 1)}
        assert [found.path for found in user_scan_files(tube)] == [scan]

    @pytest.mark.parametrize("tube, lamp_id", [
        ("6\u041f1\u041f", "\u21161"), ("7591/A", "L/1"), ("EL84: mine", "a?b")])
    def test_so_is_what_a_test_is_compared_with(self, tube: str, lamp_id: str) -> None:
        kept = health_refs.save_personal_baseline(tube, lamp_id, {"name": "as new"})
        assert kept.parent.name == stored_name(tube) and kept.stem.startswith(stored_name(lamp_id))
        assert health_refs.load_personal_baseline(tube, lamp_id)["name"] == "as new"
        for ref_id in ("one: first", "two/second"):
            health_refs.save_type_ref(tube, ref_id, {"label": ref_id})
            assert health_refs.load_type_ref(tube, ref_id)["label"] == ref_id
        health_refs.set_active_type_ref(tube, "two/second")
        assert health_refs.get_active_type_ref(tube)["label"] == "two/second"
        assert health_refs.delete_type_ref(tube, "two/second")
        assert [ref["label"] for ref in health_refs.list_type_refs(tube)] == ["one: first"]

    def test_the_tests_of_one_type_are_read(self) -> None:
        save_health_measurement("7591/A", "L1", {"timestamp": "2026-12-23T10:00:00", "name": "one"})
        save_health_measurement("EL84", "L1", {"timestamp": "2026-12-23T10:00:00", "name": "two"})
        assert [entry["name"] for entry in list_health_entries("7591/A")] == ["one"]

    def test_nobody_makes_one_by_a_rule_of_its_own(self) -> None:
        assert set(_where(r"isalnum\(\)|\[\^A-Za-z0-9_\.-\]")) == {
            "lm19/io_utils.py", "app/exports/names.py", "lm19/tube_search.py"}


class TestAScreenBehindItsAnode:
    """A scan, S/R/K and a Health test set it so, and the analysis reads it so."""

    @pytest.mark.parametrize("ua, offset, stands", [
        (250.0, 0.0, 250.0), (250.0, -20.0, 230.0), (250.0, 15.0, 265.0), (10.0, -20.0, 0.0)])
    def test_goes_no_lower_than_nothing(self, ua: float, offset: float, stands: float) -> None:
        scan = [{"ua": at, "ug1": -5.0, "ug2": max(0.0, at + offset), "ia": 1.0, "ig2": 0.1}
                for at in (100.0, 150.0, 200.0)]
        assert screen_behind(ua, offset) == TubeScreen(scan).volts(ua, None) == stands
        assert isinstance(screen_behind(10, -20), float)     # a record has 0.0 there, not 0

    def test_nobody_reckons_it_by_a_rule_of_its_own(self) -> None:
        assert set(_where(r"max\(0(\.0)?, \w[^)]* \+ [^)]*offset|max\([^)]* \+ [^)]*offset\w*, 0")) == {
            "lm19/scan/transition.py", "lm19/amplifier/sweeps.py"}


class TestTheCurveOfAPower:

    def test_comes_in_at_the_top_and_goes_to_the_end(self) -> None:
        ua, ia = power_hyperbola(12.0, ua_end=300.0, ia_top=80.0)
        assert (ua[0], ia[0]) == (pytest.approx(150.0), pytest.approx(80.0))
        assert ua[-1] == pytest.approx(300.0)
        assert ua * ia == pytest.approx(np.full(ua.size, 12_000.0))

    @pytest.mark.parametrize("ia_top", [40.0, 10.0, 0.0])
    def test_is_not_there_where_it_passes_over_the_plot(self, ia_top: float) -> None:
        ua, ia = power_hyperbola(12.0, ua_end=300.0, ia_top=ia_top)
        assert ua.size == ia.size == 0


class TestTheHintBesideAPoint:

    @pytest.fixture
    def plot(self, qtbot) -> pg.PlotWidget:
        plot = pg.PlotWidget()
        qtbot.addWidget(plot)
        plot.resize(500, 300)
        plot.setRange(xRange=(0, 100), yRange=(0, 100), padding=0)
        plot.show()
        return plot

    @pytest.mark.parametrize("x, y", [(50, 50), (99, 50), (50, 1), (50, 99), (99, 1), (1, 99)])
    def test_stays_inside_the_plot_and_off_the_point(self, plot: pg.PlotWidget, x: float, y: float) -> None:
        hint = PlotTooltip(plot)
        hint.show_at(x, y, "Ua: 250 V<br>Ia: 48 mA<br>Pa: 12.0 W")
        at = plot.mapFromScene(plot.getPlotItem().vb.mapViewToScene(pg.QtCore.QPointF(x, y)))
        assert plot.viewport().rect().contains(hint.geometry())
        assert not hint.geometry().contains(at)
        # right of the point while there is room
        assert (hint.x() > at.x()) is (x < 90)

    def test_there_is_one(self) -> None:
        assert set(_where(r"QLabel\(.*viewport\(\)|super\(\).__init__\(plot\.viewport")) == {"app/plot_tooltip.py"}


class TestAHintIsPutWhereTheCursorIs:
    """Four plots show one, each at a point of its own axes."""

    X, Y = 11.0, 3.5

    @pytest.fixture
    def put(self, monkeypatch: pytest.MonkeyPatch) -> List[Dict]:
        return calls_of(monkeypatch, PlotTooltip, "show_at")

    @pytest.mark.parametrize("plot, data", [
        ("hd_ra_plot", ("rows", [
            {"ra": ra, "half_swing": 5.0, "hd2": 3.0, "hd3": 1.0, "thd": 3.2, "pout_mw": 900.0} for ra in (5.0, 20.0)])),
        ("pareto_plot", ("points", [OptPoint(
            ub=250.0, ug2=0.0, ug1=-8.0, ra=10.0, thd=3.5, hd2=3.0, hd3=1.0, pout_mw=11_000.0, pa_mw=9000.0,
            ia_0=36.0, ua_0=250.0, amp_class="A", max_swing=8.0)]))],
        ids=["the load sweep", "the points of the optimizer"])
    def test_of_the_amplifier(self, qapp, monkeypatch: pytest.MonkeyPatch, put: List[Dict],
                              plot: str, data: Tuple[str, List]) -> None:
        tab = AmplifierTab()
        shown = getattr(tab, plot)
        setattr(shown, *data)
        view = MagicMock()
        view.sceneBoundingRect.return_value.contains.return_value = True
        at = view.mapSceneToView.return_value
        at.x.return_value, at.y.return_value = self.X, self.Y
        monkeypatch.setattr(shown, "getViewBox", lambda: view)
        shown.on_mouse_moved(None)
        assert [(call["x"], call["y"]) for call in put] == [(self.X, self.Y)]

    def test_of_a_curve_and_of_a_map(self, qtbot, put: List[Dict]) -> None:
        plot = pg.PlotWidget()
        qtbot.addWidget(plot)
        axis = np.array([0.0, 20.0])
        CurveMarker(plot)._show_at(self.X, self.Y, CurveData(x=axis, y=axis))
        HeatmapMarker(plot, z_name="Ia", z_unit="mA", z_fmt=".1f")._show_at(self.X, self.Y, 1.0)
        assert [(call["x"], call["y"]) for call in put] == [(self.X, self.Y)] * 2


class TestTheSectionsOfADocument:

    WORDS: Set[str] = {section.sid for sections in (
        report_sections.REPORT_SECTIONS, report_sections.COMPARISON_SECTIONS, report_sections.CERT_SECTIONS,
        report_sections.AMP_REPORT_SECTIONS) for section in sections}

    def test_are_asked_for_by_name(self) -> None:
        """A word mistyped would leave the section out of every document
        without a word."""
        found = []
        for rel in _source_cache.files("app"):
            for node in ast.walk(_source_cache.tree(rel)):
                if isinstance(node, ast.Compare) and isinstance(node.ops[0], (ast.In, ast.NotIn)):
                    asked = getattr(node.comparators[0], "attr", getattr(node.comparators[0], "id", ""))
                    if asked in ("secs", "sections") and isinstance(node.left, ast.Constant):
                        found.append((rel, node.lineno, node.left.value))
        assert found == []

    def test_every_word_has_a_name(self) -> None:
        named = {value for name, value in vars(report_sections).items()
                 if name.startswith("SECTION_") and isinstance(value, str)}
        assert named == self.WORDS


def test_the_errors_of_the_port_are_one_list() -> None:
    """What an exchange with a port in trouble raises: a second list, on one
    line or on three, would lack what the first has."""
    lists = {rel for rel in _source_cache.files(*PROGRAM) for node in ast.walk(_source_cache.tree(rel))
             if isinstance(node, ast.Tuple) and any(
                 getattr(one, "attr", getattr(one, "id", "")) == "SerialException" for one in node.elts)}
    assert lists == {"lm19/safe_reset.py"}


@pytest.mark.parametrize("pattern, folders, home", [
    # past it an exponent overflows: one figure for the models and the files
    (r"=\s*700(\.0)?\b", PROGRAM, {"lm19/constants.py"}),
    # signals are held back by an object that lets them go again, whatever is raised
    (r"\.blockSignals\(", PROGRAM, set()),
    # a number of a finding says nothing to who reads the code
    (r"#.*\b(ML|UX|RV|QW)-\d+|\b12\.\d+-\d+", (*PROGRAM, "tests", "tools"), set())],
    ids=["the largest exponent", "signals held back", "numbers of findings"])
def test_it_is_written_down_only_there(pattern: str, folders: Tuple[str, ...], home: Set[str]) -> None:
    found = _where(pattern, *folders)
    found.pop("tests/test_small_rules_have_one_home.py", None)
    assert set(found) == home, found


class TestWhoMayCommandTheTester:
    """(Every start and every button is walked through by
    ``test_no_run_starts_over_another.py``.)"""

    def test_is_asked_in_one_place(self) -> None:
        # (a page of the wizard says it in its own text: the tester was taken from under it)
        assert set(_where(r"msg\.(Hw_busy|Emergency_write_block)")) == {
            "app/hw_ownership.py", "app/calibration_pages.py"}
