"""The second tube of a pair made of two is the one the user chose, and no other.

The program put one there itself: with "Matched pair" off and nothing chosen
it gave the figures of a matched pair, a redraw or another screen level moved
the choice to the first tube of the list, the analysed tube stood in a pair
with itself, and a tube measured at another screen voltage was computed at
that of the first. A pair the two do not make has no figures: the panel, the
line on the plot and the tools say why instead. And a pair is told by its two
tubes: "tube A" and "tube B" said nothing with three measurements on the plots,
and a triode of another type went into a pair of pentodes without a word.
"""
from __future__ import annotations

from typing import Dict, Iterator, List, Optional, Tuple
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QMessageBox

from app.main_window import MainWindow
from i18n_setup import t
from lm19.amp_engine import WARN_PP_TWO_TYPES, AmplifierEngine, AmpParams, WorkingLineView
from lm19.amplifier.constants import CIRCUIT_PP, CIRCUIT_SE
from lm19.amplifier.distortion import KEY_IQ_TUBE_B
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED
from lm19.label_formats import tracked_screen_text
from lm19.plotting.grids import RUN_MODE_KEY
from lm19.tube_sim import ScanGrid, load_model
from tests._fixtures import LawTriode, make_triode_points

pytestmark = [pytest.mark.smoke_ui]

# ── module local constants ──
UB, BIAS, RAA, SWING = 250.0, -7.0, 20.0, 2.0
# the lamps, each with its own current: no two of them make the same pair
LAMPS = {"A1": 1.0, "B2": 1.2, "C3": 0.8, "D4": 1.1}
UPPER, LOWER = 250.0, 200.0


def _triode(lamp: str, sid: int) -> List[Dict]:
    return [dict(p, ia=round(p["ia"] * LAMPS[lamp], 4), lamp_type="ECC82", lamp_id=lamp)
            for p in make_triode_points(series_id=sid)]


def _show(window: MainWindow, *lamps: str) -> None:
    """The measurements shown from Compare: numbered from one, every time."""
    numbered = dict(enumerate(lamps, start=1))
    window._on_compare_show_main_plot(
        [p for sid, lamp in numbered.items() for p in _triode(lamp, sid)],
        {sid: f"file {lamp}" for sid, lamp in numbered.items()}, {}, {}, {})


def _pair(window: MainWindow, ug1: float = BIAS, swing: float = SWING) -> None:
    """A push-pull stage of two tubes on the panel; the second not chosen."""
    panel = window.amp_control_panel
    with QSignalBlocker(panel):         # (one analysis, of the whole of it)
        panel.circuit_combo.setCurrentIndex(panel.circuit_combo.findData(CIRCUIT_PP))
        panel.pp_matched_check.setChecked(False)
        for spin, value in ((panel.ub_spin, UB), (panel.pp_raa_spin, RAA),
                            (panel.ug1_spin, ug1), (panel.swing_spin, swing)):
            spin.setValue(value)
    panel.settings_changed.emit()


def _lamp_in(text: str) -> str:
    return next((lamp for lamp in LAMPS if lamp in text), "")


def _offered(window: MainWindow) -> List[str]:
    combo = window.amp_control_panel.pp_tube_b_combo
    return [_lamp_in(combo.itemText(i)) for i in range(combo.count())]


def _chosen(window: MainWindow) -> str:
    return _lamp_in(window.amp_control_panel.pp_tube_b_combo.currentText())


def _choose(window: MainWindow, lamp: str) -> None:
    window.amp_control_panel.pp_tube_b_combo.setCurrentIndex(_offered(window).index(lamp))
    assert _chosen(window) == lamp


def _analyse(window: MainWindow, lamp: str) -> None:
    combo = window.amp_control_panel.source_combo
    texts = [_lamp_in(combo.itemText(i)) for i in range(combo.count())]
    combo.setCurrentIndex(texts.index(lamp))


def _figures(window: MainWindow) -> Dict:
    return window.amplifier.result.pp_dist


def _said(window: MainWindow) -> str:
    return window.amp_control_panel.results_label.text()


def _drawn_on_its_own(window: MainWindow) -> WorkingLineView:
    """The line of the plot computed by itself, as it is on new readings, and
    not the one the analysis has drawn."""
    window.working_line.invalidate()
    window.working_line._recompute()
    return window.working_line.view


def _asks_for_the_second_tube(window: MainWindow) -> bool:
    """No figures and no line of a pair, and the panel and the plot say what
    to do about it."""
    view = _drawn_on_its_own(window)
    return (_figures(window) is None and _said(window) == t("amp.pp_no_tube_b")
            and view.hd is None and not view.polyline
            and window.load_line_info.text() == t("plot.Wl_no_tube_b"))


@pytest.fixture
def pair(window: MainWindow) -> Iterator[MainWindow]:
    """A1 analysed in a pair of two, C3 chosen for the second."""
    _show(window, "A1", "B2", "C3")
    _pair(window)
    _choose(window, "C3")
    assert _figures(window) is not None
    window.load_line_cb.setChecked(True)
    yield window


class TestNothingStandsForATubeThatIsNotChosen:

    def test_one_tube_alone_is_no_pair_of_two(self, window) -> None:
        """"Matched pair" taken off beside a single measurement."""
        _show(window, "A1")
        _pair(window)
        window.load_line_cb.setChecked(True)
        assert _asks_for_the_second_tube(window)
        window.amp_control_panel.pp_matched_check.click()
        matched = _figures(window)
        assert matched["balance_error"] < 0.01 and matched.get(KEY_IQ_TUBE_B) is None

    def test_the_program_does_not_choose_one(self, window) -> None:
        _show(window, "A1", "B2", "C3")
        _pair(window)
        window.load_line_cb.setChecked(True)
        assert _offered(window) == ["B2", "C3"] and _chosen(window) == ""
        assert _asks_for_the_second_tube(window)
        _choose(window, "B2")
        assert _figures(window)[KEY_IQ_TUBE_B] > _figures(window)["iq_per_tube"]


class TestTheOneChosenStays:

    def test_when_the_plots_are_drawn_again(self, pair) -> None:
        before = dict(_figures(pair))
        pair.plot_mgr.render_all()
        assert _chosen(pair) == "C3"
        assert _figures(pair)["thd"] == before["thd"]
        assert _figures(pair)[KEY_IQ_TUBE_B] == before[KEY_IQ_TUBE_B]

    def test_when_another_tube_is_analysed(self, pair) -> None:
        before = dict(_figures(pair))
        _analyse(pair, "B2")
        assert _offered(pair) == ["A1", "C3"] and _chosen(pair) == "C3"
        assert _figures(pair)["iq_per_tube"] == pytest.approx(
            LAMPS["B2"] * before["iq_per_tube"], rel=0.02)
        assert _figures(pair)[KEY_IQ_TUBE_B] == pytest.approx(before[KEY_IQ_TUBE_B], rel=0.02)

    def test_when_it_is_shown_under_another_number(self, pair) -> None:
        """... its own given to another lamp."""
        current = _figures(pair)[KEY_IQ_TUBE_B]
        _show(pair, "A1", "B2", "D4", "C3")
        assert _chosen(pair) == "C3"
        assert _figures(pair)[KEY_IQ_TUBE_B] == current


class TestThePairIsToldByItsTubes:

    def test_on_the_panel_and_on_the_plot(self, pair) -> None:
        names = pair.plot_mgr.series_list()
        assert len(set(names.values())) == 3
        for second, sid in (("C3", 3), ("B2", 2)):
            _choose(pair, second)
            _drawn_on_its_own(pair)
            assert t("amp.pp_tubes_line", a=names[1], b=names[sid]) in _said(pair)
            assert pair.load_line_info.text().startswith(f"{names[1]} + {names[sid]} ")

    def test_a_stage_of_one_by_that_one(self, pair) -> None:
        circuits = pair.amp_control_panel.circuit_combo
        circuits.setCurrentIndex(circuits.findData(CIRCUIT_SE))
        _drawn_on_its_own(pair)
        names = pair.plot_mgr.series_list()
        assert pair.load_line_info.text().startswith(names[1])
        assert not any(names[sid] in text for sid in (2, 3)
                       for text in (pair.load_line_info.text(), _said(pair)))

    def test_what_there_is_no_other_of_goes_without_a_name(self, window) -> None:
        _show(window, "A1")
        window.load_line_cb.setChecked(True)
        assert _drawn_on_its_own(window).polyline
        assert _lamp_in(window.load_line_info.text()) == ""

    @pytest.mark.parametrize("second, told", [
        ({"lamp_type": "6N6P"}, True), ({}, False),
        ({"lamp_type": ""}, False)], ids=["another type", "the same", "not known"])
    def test_a_tube_of_another_type_is_said(self, window, second: Dict[str, str],
                                            told: bool) -> None:
        """... and computed: which two make the pair is the user's to say."""
        window._on_compare_show_main_plot(
            _triode("A1", 1) + [{**p, **second} for p in _triode("B2", 2)],
            {1: "file A1", 2: "file B2"}, {}, {}, {})
        _pair(window)
        _choose(window, "B2")
        assert _figures(window) is not None
        warned = [w["code"] for source in window.amplifier.result.per_source.values()
                  for w in source.warnings]
        assert (WARN_PP_TWO_TYPES in warned) is told
        assert (t("amp.warn_pp_two_types", tube_a="ECC82", tube_b="6N6P")
                in _said(window)) is told


class TestItLeavesWithItsMeasurement:

    def test_shown_no_more(self, pair) -> None:
        """Another lamp stands under its number."""
        _show(pair, "A1", "B2")
        _choose(pair, "B2")
        _show(pair, "A1", "C3")
        assert _offered(pair) == ["C3"] and _chosen(pair) == ""
        assert _asks_for_the_second_tube(pair)

    def test_cleared_off_the_plots(self, pair) -> None:
        pair.plot_mgr.clear_series([3])
        assert _offered(pair) == ["B2"] and _chosen(pair) == ""
        assert _asks_for_the_second_tube(pair)

    def test_made_the_analysed_one(self, pair) -> None:
        """A tube makes no pair with itself."""
        _analyse(pair, "C3")
        assert _offered(pair) == ["A1", "B2"] and _chosen(pair) == ""
        assert _asks_for_the_second_tube(pair)


class TestAModelOfTheTubeIsThatTube:

    def _with_a_model(self, window: MainWindow, model: object) -> None:
        plots = window.plot_mgr
        plots.points = plots.points + _triode("A1", 7)
        plots.series_models[7], plots.series_model_parents[7] = model, 1
        plots.series_labels[7] = "a model of A1"
        plots.render_all()

    def test_a_fit_of_the_analysed_tube_is_not_its_second(self, pair) -> None:
        self._with_a_model(pair, LawTriode())
        assert _offered(pair) == ["B2", "C3"] and _chosen(pair) == "C3"

    def test_a_model_of_the_reference_is_a_tube_of_its_own(self, pair) -> None:
        self._with_a_model(pair, load_model("ECC82"))
        assert _offered(pair) == ["B2", "C3", "A1"]


def _pentode(lamp: str, sid: int, *levels: float) -> List[Dict]:
    model = load_model("EL84")
    return [dict(p, ia=round(p["ia"] * LAMPS[lamp], 4), series_id=sid,
                 lamp_type="EL84", lamp_id=lamp)
            for level in levels
            for p in model.generate_scan(ScanGrid(
                ua=(20, 340, 20), ug1=(-16, 0, 1), ug2=(level, level, 1), uh=6.3, ih=0.76))]


@pytest.fixture
def at_two_screens(window: MainWindow) -> MainWindow:
    """A1 measured at both screen voltages, B2 at the lower one alone."""
    window._on_compare_show_main_plot(
        _pentode("A1", 1, LOWER, UPPER) + _pentode("B2", 2, LOWER),
        {1: "file A1", 2: "file B2"}, {}, {}, {})
    _pair(window, ug1=-9.0, swing=6.0)
    _choose(window, "B2")
    window.load_line_cb.setChecked(True)
    return window


def _at_the_screen(window: MainWindow, volts: float) -> None:
    combo = window.ug2_calc_combo
    combo.setCurrentIndex(combo.findText(f"{volts:g}"))
    assert window.amplifier.stage.as_analysed().ug2_filter == volts


VOLTAGES = {"screen_a": f"{UPPER:g} V", "screen_b": f"{LOWER:g} V"}


class TestBothScreensStandOnOneSupply:

    def test_a_tube_measured_at_another_screen_makes_no_pair(self, at_two_screens) -> None:
        """Computed at the screen of the first, it rested at 3 mA beside 21."""
        window = at_two_screens
        _at_the_screen(window, UPPER)
        assert _figures(window) is None
        assert _said(window) == t("amp.pp_screens_apart", **VOLTAGES)
        assert not _drawn_on_its_own(window).polyline
        assert window.load_line_info.text() == t("plot.Wl_screens_apart", **VOLTAGES)

    def test_at_the_screen_of_both_they_make_one(self, at_two_screens) -> None:
        _at_the_screen(at_two_screens, LOWER)
        assert _figures(at_two_screens)[KEY_IQ_TUBE_B] == pytest.approx(
            LAMPS["B2"] * _figures(at_two_screens)["iq_per_tube"], rel=0.02)
        assert _chosen(at_two_screens) == "B2"


# (how the screen of a tube stood: at its own voltages, or that far from the
# anode; none — a triode)
_FED = {
    "250": lambda ua: (250.0,), "248": lambda ua: (248.0,), "240": lambda ua: (240.0,),
    "200 and 300": lambda ua: (200.0, 300.0), "200 and 250": lambda ua: (200.0, 250.0),
    "on the anode": lambda ua: (ua,), "3 V over the anode": lambda ua: (ua + 3.0,),
    "20 V over the anode": lambda ua: (ua + 20.0,), "none": lambda ua: (0.0,)}
_TIED = [name for name in _FED if "anode" in name]


def _refusal(one: str, other: str, asked: Optional[float]) -> Optional[Dict[str, str]]:
    """What the engine says against the pair of a tube fed so and another."""
    points = [{"ua": ua, "ug1": ug1, "ug2": ug2, "ig2": 1.0 if ug2 else 0.0,
               "ia": max(0.1, 0.1 * ua + 4.0 * ug1 + 20.0), "series_id": sid,
               RUN_MODE_KEY: (TOPOLOGY_TRIODE if fed == "none" else
                              TOPOLOGY_TRIODE_CONNECTED if fed in _TIED else TOPOLOGY_PENTODE)}
              for sid, fed in ((1, one), (2, other)) for ug1 in (-8.0, -4.0, 0.0)
              for ua in (50.0, 150.0, 250.0, 350.0) for ug2 in _FED[fed](ua)]
    engine = AmplifierEngine()
    engine.set_data(points)
    refused = engine.pair_refusal(AmpParams(
        circuit=CIRCUIT_PP, pp_matched=False, series_id=1, pp_tube_b_sid=2, ug2_filter=asked))
    return None if refused is None else refused.figures


class TestHowFarApartIsApart:

    @pytest.mark.parametrize("one, other, asked", [
        ("250", "250", 250.0), ("250", "248", 250.0), ("250", "200 and 250", 250.0),
        ("200 and 300", "200 and 300", None), ("on the anode", "on the anode", None),
        ("on the anode", "3 V over the anode", None), ("none", "none", None),
        ("none", "250", 250.0)])
    def test_fed_alike(self, one: str, other: str, asked: Optional[float]) -> None:
        assert _refusal(one, other, asked) is None
        assert _refusal(other, one, asked) is None

    @pytest.mark.parametrize("one, other, asked, said", [
        ("250", "240", 250.0, ("250 V", "240 V")),
        # (between two levels of the other: both are named)
        ("250", "200 and 300", 250.0, ("250 V", "200, 300 V")),
        ("250", "on the anode", 250.0, ("250 V", tracked_screen_text(0.0))),
        ("on the anode", "20 V over the anode", None,
         (tracked_screen_text(0.0), tracked_screen_text(20.0)))])
    def test_fed_apart(self, one: str, other: str, asked: Optional[float],
                       said: Tuple[str, str]) -> None:
        assert _refusal(one, other, asked) == dict(zip(("screen_a", "screen_b"), said))


@pytest.fixture
def warned_of(monkeypatch: pytest.MonkeyPatch) -> List[Tuple[str, str]]:
    seen: List[Tuple[str, str]] = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(
        lambda _parent, title, text, *_a, **_k: seen.append((title, text))))
    return seen


class TestTheToolsRefuseWhatThePanelRefuses:

    @pytest.fixture(params=["no second tube", "screens apart"])
    def refused(self, request, at_two_screens) -> Tuple[MainWindow, str]:
        window = at_two_screens
        _at_the_screen(window, UPPER)
        if request.param == "no second tube":
            window.amp_control_panel.pp_tube_b_combo.setCurrentIndex(-1)
            return window, t("amp.pp_no_tube_b")
        return window, t("amp.pp_screens_apart", **VOLTAGES)

    def test_the_load_sweep(self, refused, warned_of) -> None:
        window, why = refused
        window.amplifier.show_load_sweep()
        assert warned_of == [(t("plot.Ra_sweep"), why)]

    def test_auto_q(self, refused, warned_of) -> None:
        window, why = refused
        bias = window.amp_control_panel.ug1_spin.value()
        window.amplifier.auto_q()
        assert warned_of == [(t("amp.auto_q"), why)]
        assert window.amp_control_panel.ug1_spin.value() == bias

    def test_the_optimizer(self, refused, monkeypatch) -> None:
        window, why = refused
        started = MagicMock()
        monkeypatch.setattr("app.optimize_worker.OptimizeWorker", started)
        window.amplifier.optimizer.run()
        assert not started.called
        assert window.amp_control_panel.optimizer.opt_status_label.text() == why

    def test_the_check_in_ltspice_and_the_report(self, refused, warned_of) -> None:
        window, why = refused
        window.amplifier.verifier.start()
        window.amplifier.report.export()
        assert warned_of == [(t("report.Verify_btn"), why), (t("msg.Export_PDF"), why)]


class TestTheToolsTakeTheSecondTubeChosen:

    def test_the_optimizer_and_the_load_sweep(self, pair, monkeypatch) -> None:
        handed: Dict[str, List[Dict]] = {}

        def worker(**asked: object) -> MagicMock:
            handed["optimizer"] = asked["points_b"]
            return MagicMock()

        def sweep(points: List[Dict], *_a: object, points_b: List[Dict], **_k: object) -> List:
            handed["sweep"] = points_b
            return []

        monkeypatch.setattr("app.optimize_worker.OptimizeWorker", worker)
        monkeypatch.setattr("lm19.amplifier.sweep_ra_pp", sweep)
        monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *_a, **_k: None))
        pair.amplifier.optimizer.run()
        pair.amplifier.show_load_sweep()
        for points_b in (handed["optimizer"], handed["sweep"]):
            assert {p["lamp_id"] for p in points_b} == {"C3"}

    def test_the_schematic(self, pair, monkeypatch) -> None:
        """The export starts on the pair of the panel; the second tube of a
        pair that is not on it is no part of another circuit."""
        exported: Dict[str, object] = {}
        monkeypatch.setattr("app.plots_export.export_spice",
                            lambda **asked: exported.update(asked))
        pair.exports.spice()
        assert (exported["source_sid"], exported["tube_b_sid"]) == (1, 3)
        circuits = pair.amp_control_panel.circuit_combo
        circuits.setCurrentIndex(circuits.findData(CIRCUIT_SE))
        pair.exports.spice()
        assert exported["tube_b_sid"] is None
