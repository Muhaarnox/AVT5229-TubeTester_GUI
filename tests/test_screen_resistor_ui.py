"""The screen resistor in the amplifier panel and in the results.

What the user enters has to reach the analysis as entered, and only
where the row is shown; what the analysis finds out about the screen
has to reach the results, in every language.
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Tuple

import pyqtgraph as pg
import pytest

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog

from app import amplifier_report
from app.amp_control_panel import AmpControlPanel
from app.amplifier_report import format_source_results, screen_feed_lines
from app.amplifier_tab import AmplifierTab
from app.ui_theme import COLOR_WHITE
from app.amplifier_controller import AmplifierController
from app.working_line import WorkingLineController
from i18n_setup import available_locales, t, translator_for
from lm19.amp_engine import (
    WARN_SCREEN_RESISTOR_NEEDS_MODEL,
    WARN_SCREEN_RESISTOR_NOT_APPLICABLE,
    AmplifierEngine,
    AmpParams,
)
from lm19.amplifier import SCREEN_RESISTOR_CIRCUITS, CoupledStageModel
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    CIRCUITS,
    HD_METHOD_DFT,
)
from lm19.constants import MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS
from lm19.label_formats import watts_text
from lm19.optimizer import OPT_WARN_SCREEN_RESISTOR_NOT_APPLIED
from tests._main_window import stages_auto_q_weighs, window_of_tools

pytestmark = [pytest.mark.smoke_ui, pytest.mark.usefixtures("qapp")]

RESISTOR_KOHM = 4.7
SUPPLY_V = 280.0
UB = 300.0
UG2_SCAN = 250.0
# every text of the feature, by the section of the locale file it is in
SCREEN_KEYS: Dict[str, Tuple[str, ...]] = {
    "amp": (
        "screen_resistor", "screen_resistor_none", "screen_resistor_tip",
        "screen_supply", "screen_supply_anode", "screen_supply_tip",
        "screen_bypass", "screen_bypass_tip",
        "screen_feed_line", "screen_feed_bypassed", "screen_feed_unbypassed",
        "screen_feed_signal_line", "screen_feed_held_line",
        "screen_feed_settled_line", "screen_feed_settled_numbers",
        "screen_feed_settled_unsolved",
        "legend_thd_settled", "legend_pout_settled",
        f"warn_{WARN_SCREEN_RESISTOR_NEEDS_MODEL}",
        f"warn_{WARN_SCREEN_RESISTOR_NOT_APPLICABLE}",
        f"opt_warn_{OPT_WARN_SCREEN_RESISTOR_NOT_APPLIED}",
    ),
    "plot": ("Wl_no_screen_resistor",),
}


@pytest.fixture()
def panel():
    widget = AmpControlPanel()
    yield widget
    widget.close()


def _select_circuit(panel: AmpControlPanel, circuit: str) -> None:
    panel.circuit_combo.setCurrentIndex(panel.circuit_combo.findData(circuit))


def _line_key(params: AmpParams) -> tuple:
    controller = WorkingLineController.__new__(WorkingLineController)
    controller._points_epoch = 0
    return controller._params_key(params)


def _enter(panel: AmpControlPanel, *, resistor: float = RESISTOR_KOHM,
           supply: float = SUPPLY_V, bypass: bool = True) -> None:
    panel.screen_resistor_spin.setValue(resistor)
    panel.screen_supply_spin.setValue(supply)
    panel.screen_bypass_cb.setChecked(bypass)


class TestTheRow:

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_shown_where_the_resistor_is_computed(
        self, panel, circuit: str,
    ) -> None:
        _select_circuit(panel, circuit)
        assert panel._screen_widget.isHidden() is (
            circuit not in SCREEN_RESISTOR_CIRCUITS)

    def test_what_feeds_it_waits_for_a_resistor(self, panel) -> None:
        feed = (panel.screen_supply_spin, panel.screen_bypass_cb,
                panel._screen_supply_label)
        assert panel.screen_resistor_spin.value() == 0.0
        assert not any(widget.isEnabled() for widget in feed)
        panel.screen_resistor_spin.setValue(RESISTOR_KOHM)
        assert all(widget.isEnabled() for widget in feed)
        panel.screen_resistor_spin.setValue(0.0)
        assert not any(widget.isEnabled() for widget in feed)

    def test_empty_fields_say_what_they_mean(self, panel) -> None:
        assert panel.screen_resistor_spin.specialValueText() == t(
            "amp.screen_resistor_none")
        assert panel.screen_supply_spin.specialValueText() == t(
            "amp.screen_supply_anode")
        assert panel.screen_resistor_spin.minimum() == 0.0
        assert panel.screen_supply_spin.minimum() == 0.0
        # a stopper of a hundred ohms and a megohm of a dropper both fit
        assert panel.screen_resistor_spin.decimals() >= 2
        assert panel.screen_resistor_spin.maximum() >= 2000.0

    def test_every_control_explains_itself(self, panel) -> None:
        assert panel.screen_resistor_spin.toolTip() == t(
            "amp.screen_resistor_tip")
        assert panel.screen_supply_spin.toolTip() == t(
            "amp.screen_supply_tip")
        assert panel.screen_bypass_cb.toolTip() == t("amp.screen_bypass_tip")

    def test_the_supply_field_shows_its_empty_text_whole(self, panel) -> None:
        """Qt sizes a spin box for its numbers; the words it shows in
        place of zero need the room of the edit margins on top."""
        spin = panel.screen_supply_spin
        assert spin.specialValueText() == t("amp.screen_supply_anode")
        assert spin.minimumWidth() > spin.sizeHint().width()

    @pytest.mark.parametrize("locale", available_locales())
    def test_the_capacitor_tooltip_names_the_plot_and_its_curves(
        self, locale: str,
    ) -> None:
        """By the title the plot carries and by what its legend calls
        the second pair of curves — in every language."""
        tr = translator_for(locale)
        text = tr("amp.screen_bypass_tip")
        assert tr("amp.thd_vs_amplitude") in text
        legends = [tr("amp.legend_thd_settled"),
                   tr("amp.legend_pout_settled")]
        brackets = chr(0xFF08) + chr(0xFF09)
        shared = os.path.commonprefix(
            [legend[::-1] for legend in legends])[::-1].strip(
                " ,()" + brackets)
        assert len(shared) >= 4, legends
        assert shared in text


class TestWhatTheAnalysisGets:

    @pytest.mark.parametrize("circuit", sorted(SCREEN_RESISTOR_CIRCUITS))
    def test_as_entered(self, panel, circuit: str) -> None:
        _select_circuit(panel, circuit)
        _enter(panel)
        params = panel.params_snapshot()
        assert params.screen_resistor == RESISTOR_KOHM
        assert params.screen_supply == SUPPLY_V
        assert params.screen_bypass is True
        panel.screen_bypass_cb.setChecked(False)
        assert panel.params_snapshot().screen_bypass is False

    def test_no_supply_entered_means_the_anode_supply(self, panel) -> None:
        _enter(panel, supply=0.0)
        params = panel.params_snapshot()
        assert params.screen_resistor == RESISTOR_KOHM
        assert params.screen_supply is None

    def test_without_a_resistor_nothing_is_asked_for(self, panel) -> None:
        _enter(panel, resistor=0.0)
        params = panel.params_snapshot()
        assert params.screen_resistor is None
        assert params.screen_supply is None
        assert params.screen_bypass is False

    @pytest.mark.parametrize(
        "circuit", sorted(CIRCUITS - SCREEN_RESISTOR_CIRCUITS))
    def test_a_hidden_row_does_not_act(self, panel, circuit: str) -> None:
        _enter(panel)
        _select_circuit(panel, circuit)
        params = panel.params_snapshot()
        assert params.screen_resistor is None
        assert params.screen_supply is None
        assert params.screen_bypass is False
        assert panel.optimizer_constraints().screen_resistor == 0.0

    @pytest.mark.parametrize("circuit", sorted(SCREEN_RESISTOR_CIRCUITS))
    def test_the_optimizer_is_told(self, panel, circuit: str) -> None:
        _select_circuit(panel, circuit)
        assert panel.optimizer_constraints().screen_resistor == 0.0
        _enter(panel)
        assert panel.optimizer_constraints().screen_resistor == RESISTOR_KOHM


class TestANewAnalysisIsAskedFor:

    @pytest.mark.parametrize("control", [
        "screen_resistor_spin", "screen_supply_spin", "screen_bypass_cb"])
    def test_every_field_says_that_the_settings_changed(
        self, panel, control: str,
    ) -> None:
        _enter(panel, bypass=False)
        calls: List[int] = []
        panel.settings_changed.connect(lambda: calls.append(1))
        widget = getattr(panel, control)
        if control == "screen_bypass_cb":
            widget.setChecked(True)
        else:
            widget.setValue(widget.value() + widget.singleStep())
        assert calls


class TestTheLiveLineFollows:

    @pytest.mark.parametrize("control", [
        "screen_resistor_spin", "screen_supply_spin", "screen_bypass_cb"])
    @pytest.mark.parametrize("circuit", sorted(SCREEN_RESISTOR_CIRCUITS))
    def test_every_field_moves_the_line_and_says_so(
        self, panel, circuit: str, control: str,
    ) -> None:
        _select_circuit(panel, circuit)
        _enter(panel, bypass=False)
        calls: List[int] = []
        panel.connect_params_changed(lambda *args: calls.append(1))
        before = _line_key(panel.params_snapshot())
        widget = getattr(panel, control)
        if control == "screen_bypass_cb":
            widget.setChecked(True)
        else:
            widget.setValue(widget.value() + widget.singleStep())
        assert calls
        assert _line_key(panel.params_snapshot()) != before


# summaries of a screen feed as the analysis hands them over
_FOLLOWING: Dict[str, object] = {
    "supply_v": 280.0, "resistor_kohm": 4.7, "bypassed": False,
    "screen_rest_v": 268.0, "ig2_rest_ma": 2.555, "drop_rest_v": 12.01,
    "resistor_rest_mw": 30.7, "pg2_rest_mw": 684.8, "half_swing": 5.0,
    "screen_min_v": 255.2, "screen_max_v": 278.0, "ig2_mean_ma": 2.7,
    "resistor_signal_mw": 48.2,
}
_HELD_AT_REST: Dict[str, object] = {
    **_FOLLOWING, "bypassed": True, "screen_min_v": 268.0,
    "screen_max_v": 268.0, "ig2_mean_ma": 2.77,
}
del _HELD_AT_REST["resistor_signal_mw"]
# ... with the state a signal that lasts settles the screen in
_HELD: Dict[str, object] = {
    **_HELD_AT_REST, "sag_v": 1.007, "settled_screen_v": 266.99,
    "settled_ig2_mean_ma": 2.731, "resistor_signal_mw": 36.1,
}
# ... and the distortion computed there
_HELD_NUMBERS: Dict[str, object] = {
    **_HELD, "settled_thd": 4.126, "settled_pout_mw": 5321.0,
    "settled_method": HD_METHOD_DFT,
}
# ... or no such state found
_HELD_UNSOLVED: Dict[str, object] = {
    **_HELD_AT_REST, "settled_unsolved": True}
_REST_ONLY: Dict[str, object] = {key: _FOLLOWING[key] for key in (
    "supply_v", "resistor_kohm", "bypassed", "screen_rest_v",
    "ig2_rest_ma", "drop_rest_v", "resistor_rest_mw", "pg2_rest_mw")}


class TestResultLines:

    FOLLOWING = _FOLLOWING
    HELD = _HELD
    HELD_NUMBERS = _HELD_NUMBERS
    HELD_UNSOLVED = _HELD_UNSOLVED
    REST_ONLY = _REST_ONLY

    def test_no_resistor_no_lines(self) -> None:
        assert screen_feed_lines(None) == []
        assert screen_feed_lines({}) == []

    def test_the_rest_point(self) -> None:
        lines = screen_feed_lines(self.REST_ONLY)
        assert lines == [t(
            "amp.screen_feed_line", supply="280", r="4.7",
            mode=t("amp.screen_feed_unbypassed"), rest="268", ig2="2.56",
            drop="12.0", p="31")]

    def test_a_screen_that_moves(self) -> None:
        lines = screen_feed_lines(self.FOLLOWING)
        assert len(lines) == 2
        assert t("amp.screen_feed_unbypassed") in lines[0]
        assert lines[1] == t(
            "amp.screen_feed_signal_line", lo="255", hi="278", ig2="2.70",
            p="48")

    def test_a_screen_that_is_held(self) -> None:
        lines = screen_feed_lines(self.HELD)
        assert len(lines) == 3
        assert t("amp.screen_feed_bypassed") in lines[0]
        # whose numbers stand above: those of the screen at rest
        assert lines[1] == t("amp.screen_feed_held_line")
        # a sag of a volt is a shift of minus a volt
        assert lines[2] == t(
            "amp.screen_feed_settled_line", screen="267", shift="-1.0",
            ig2="2.73", p="36")
        risen = screen_feed_lines({**self.HELD, "sag_v": -0.42})
        assert risen[2] == t(
            "amp.screen_feed_settled_line", screen="267", shift="+0.4",
            ig2="2.73", p="36")

    def test_the_settled_state_carries_its_numbers_and_their_method(
        self,
    ) -> None:
        bare = screen_feed_lines(self.HELD)
        lines = screen_feed_lines(self.HELD_NUMBERS)
        assert lines[:2] == bare[:2] and len(lines) == 3
        numbers = t("amp.screen_feed_settled_numbers", thd="4.13",
                    pout="5.321",
                    method=amplifier_report.method_label(HD_METHOD_DFT))
        assert lines[2] == bare[2] + " " + numbers
        assert HD_METHOD_DFT not in numbers and "4.13" in numbers
        # no numbers computed: none shown
        assert t("amp.screen_feed_settled_numbers", thd="", pout="",
                 method="")[:3] not in bare[2]

    def test_a_state_that_was_not_found_is_said(self) -> None:
        lines = screen_feed_lines(self.HELD_UNSOLVED)
        assert lines[1:] == [t("amp.screen_feed_held_line"),
                             t("amp.screen_feed_settled_unsolved")]

    def test_a_held_screen_without_a_swing_has_the_rest_point_only(
        self,
    ) -> None:
        feed = {**self.REST_ONLY, "bypassed": True}
        assert len(screen_feed_lines(feed)) == 1

    @pytest.mark.parametrize("locale", available_locales())
    def test_every_language_fills_every_number(
        self, monkeypatch, locale: str,
    ) -> None:
        monkeypatch.setattr(amplifier_report, "t", translator_for(locale))
        feeds = (self.FOLLOWING, self.HELD, self.HELD_NUMBERS,
                 self.HELD_UNSOLVED, self.REST_ONLY)
        texts = []
        for feed in feeds:
            lines = screen_feed_lines(feed)
            texts.append(lines)
            for line in lines:
                assert "%{" not in line and "amp." not in line
            # the block as a whole says where the screen stands
            assert "280" in lines[0] and "2.56" in lines[0]
        settled = texts[2][2]
        for number in ("267", "-1.0", "2.73", "36", "4.13", "5.321",
                       amplifier_report.method_label(HD_METHOD_DFT)):
            assert number in settled, number
        # every line of the block is a text of its own
        flat = [line for lines in texts[:4] for line in lines[1:]]
        assert len(set(flat)) == 5


class TestTheResultsShowThem:

    @staticmethod
    def _result(el84, circuit: str, **overrides: object) -> object:
        model, points = el84
        engine = AmplifierEngine()
        engine.set_data(points, series_labels={}, srk=None, is_triode=False,
                        series_models={0: model})
        fields: Dict[str, object] = dict(
            circuit=circuit, ub=UB, ra=5.2, pp_raa=8.0, ug1_bias=-9.0,
            half_swing=5.0, ug2_filter=UG2_SCAN, hd_method=HD_METHOD_DFT,
            series_id=0, sources=[SOURCE_MEASUREMENTS],
            screen_resistor=RESISTOR_KOHM, screen_supply=SUPPLY_V,
            amp_steps=2, ra_steps=2)
        fields.update(overrides)
        return engine.analyze(AmpParams(**fields))

    @pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_SE_XFMR])
    def test_single_ended_panel(self, el84, monkeypatch, circuit: str) -> None:
        result = self._result(el84, circuit)
        source = result.per_source[SOURCE_MEASUREMENTS]
        assert source.screen_feed is not None
        seen: List[object] = []
        real = amplifier_report.screen_feed_lines

        def spy(feed):
            seen.append(feed)
            return real(feed)

        monkeypatch.setattr(amplifier_report, "screen_feed_lines", spy)
        html = format_source_results(source, 12.0,
                                     ug2_filter=UG2_SCAN)
        assert seen == [source.screen_feed]
        for line in real(source.screen_feed):
            assert line in html

    @pytest.mark.parametrize(
        "circuit", [CIRCUIT_SE, CIRCUIT_SE_XFMR, CIRCUIT_PP])
    def test_a_held_screen_shows_both_its_states(
        self, el84, circuit: str,
    ) -> None:
        result = self._result(el84, circuit, screen_bypass=True,
                              screen_resistor=22.0)
        feed = result.per_source[SOURCE_MEASUREMENTS].screen_feed
        assert feed["sag_v"] > 0.5 and feed["settled_thd"] > 0.0
        tab = AmplifierTab()
        try:
            html = tab.format_results_html(result)
        finally:
            tab.close()
        lines = screen_feed_lines(feed)
        assert len(lines) == 3
        assert t("amp.screen_feed_settled_numbers",
                 thd=f"{feed['settled_thd']:.2f}",
                 pout=watts_text(feed["settled_pout_mw"]),
                 method=amplifier_report.method_label(feed["settled_method"])) in lines[2]
        # (the name of the method, not its code)
        assert feed["settled_method"] not in lines[2]
        for line in lines:
            assert line in html

    def test_push_pull_panel(self, el84) -> None:
        result = self._result(el84, CIRCUIT_PP)
        feed = result.per_source[SOURCE_MEASUREMENTS].screen_feed
        assert feed is not None
        tab = AmplifierTab()
        try:
            html = tab.format_results_html(result)
        finally:
            tab.close()
        lines = screen_feed_lines(feed)
        assert len(lines) == 2
        for line in lines:
            assert line in html

    @pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_SE_XFMR])
    def test_the_q_point_names_the_screen_where_it_rests(
        self, el84, circuit: str,
    ) -> None:
        """Behind a resistor the screen is not at the measured level
        the analysis was asked with; the line of the rest point must not
        say it is."""
        def shown(result: object) -> str:
            tab = AmplifierTab()
            try:
                return tab.format_results_html(result)
            finally:
                tab.close()

        result = self._result(el84, circuit)
        feed = result.per_source[SOURCE_MEASUREMENTS].screen_feed
        rests = f"Ug2={feed['screen_rest_v']:.0f}V"
        measured = f"Ug2={UG2_SCAN:.0f}V"
        assert rests != measured
        html = shown(result)
        assert rests in html and measured not in html
        assert measured in shown(
            self._result(el84, circuit, screen_resistor=None))

    @pytest.mark.parametrize(
        "circuit", [CIRCUIT_SE, CIRCUIT_SE_XFMR, CIRCUIT_PP])
    def test_a_plain_stage_has_no_such_lines(self, el84, circuit: str) -> None:
        result = self._result(el84, circuit, screen_resistor=None)
        tab = AmplifierTab()
        try:
            html = tab.format_results_html(result)
        finally:
            tab.close()
        assert t("amp.screen_feed_unbypassed") not in html
        assert t("amp.screen_feed_bypassed") not in html


class TestTheSecondCurve:
    """The amplitude plot of a stage whose screen is held by a
    capacitor: the sweep with the screen at rest and, dotted, the sweep
    of the stage settled under each swing."""

    @staticmethod
    def _rendered(el84, **overrides: object) -> Tuple[AmplifierTab, object]:
        fields: Dict[str, object] = dict(
            ug1_bias=-11.0, half_swing=9.0, screen_resistor=22.0,
            amp_steps=5)
        fields.update(overrides)
        result = TestTheResultsShowThem._result(el84, CIRCUIT_PP, **fields)
        tab = AmplifierTab()
        tab.render(result)
        return tab, result

    @staticmethod
    def _named(tab: AmplifierTab) -> Dict[str, object]:
        return {item.name(): item
                for item in tab.thd_pout_plot.listDataItems()
                if item.name()}

    def test_it_is_drawn_dotted_under_its_own_name(self, el84) -> None:
        tab, result = self._rendered(el84, screen_bypass=True)
        try:
            rows = result.per_source[SOURCE_MEASUREMENTS].sweep_amp_settled
            assert rows
            named = self._named(tab)
            thd = named[t("amp.legend_thd_settled")]
            x, y = thd.getData()
            assert list(x) == [row["half_swing"] for row in rows]
            assert list(y) == [row["thd"] for row in rows]
            assert thd.opts["pen"].style() == Qt.PenStyle.DotLine
            # the sweep at rest keeps its solid line and its name
            assert named[t("amp.legend_thd")].opts["pen"].style() == (
                Qt.PenStyle.SolidLine)
            assert t("amp.legend_pout_settled") in named
            # the power of both sweeps is on the second axis
            powers = [item.getData() for item in
                      tab.thd_pout_plot.power_view.addedItems]
            assert len(powers) == 2
            assert list(powers[1][1]) == pytest.approx(
                [row["pout_mw"] / 1000.0 for row in rows])
            assert list(powers[1][0]) == [row["half_swing"] for row in rows]
        finally:
            tab.close()

    def test_with_two_sources_no_other_curve_has_its_pen(self, el84) -> None:
        """The curves of several sources share one colour per source
        and differ by pen style alone: the sustained signal gets a style
        no other curve of its source has."""
        tab, result = self._rendered(el84, screen_bypass=True)
        try:
            result.per_source[MODEL_TYPE_KOREN] = (
                result.per_source[SOURCE_MEASUREMENTS])
            tab.render(result)
            from app.amplifier_tab import source_label
            suffix = f" [{source_label(SOURCE_MEASUREMENTS)}]"
            styles = {
                item.name()[:-len(suffix)]: item.opts["pen"].style()
                for item in tab.thd_pout_plot.listDataItems()
                if item.name() and item.name().endswith(suffix)}
            settled = {t("amp.legend_thd_settled"),
                       t("amp.legend_pout_settled")}
            assert settled <= set(styles) and len(styles) >= 6
            sustained = {styles[name] for name in settled}
            assert len(sustained) == 1
            assert not sustained & {style for name, style in styles.items()
                                    if name not in settled}
        finally:
            tab.close()

    def test_the_marks_of_the_analysed_point_are_visible(self, el84) -> None:
        """The vertical marks at the analysed swing and at the analysed
        load are drawn in a colour the white plot shows."""
        result = TestTheResultsShowThem._result(
            el84, CIRCUIT_SE, screen_resistor=None)
        tab = AmplifierTab()
        try:
            tab.render(result)
            background = pg.mkColor(COLOR_WHITE).name()
            for plot, at in ((tab.thd_pout_plot, result.params.half_swing),
                             (tab.hd_ra_plot, result.params.ra)):
                marks = [item for item in plot.items()
                         if isinstance(item, pg.InfiniteLine)
                         and item.angle == 90 and item.value() == at]
                assert len(marks) == 1
                assert marks[0].pen.color().name() != background
        finally:
            tab.close()

    def test_the_power_axis_holds_the_larger_of_the_two(
        self, el84, monkeypatch,
    ) -> None:
        tab, result = self._rendered(el84, screen_bypass=True)
        try:
            source = result.per_source[SOURCE_MEASUREMENTS]
            top = max(row["pout_mw"] for row in source.sweep_amp) / 1000.0
            source.sweep_amp_settled[-1]["pout_mw"] = 3000.0 * top
            ranges: List[Tuple[float, float]] = []
            monkeypatch.setattr(
                tab.thd_pout_plot.power_view, "setRange",
                lambda yRange=None, **kwargs: ranges.append(yRange))
            tab.render(result)
            assert ranges and ranges[-1][1] > 2.9 * top
        finally:
            tab.close()

    def test_a_stage_with_one_state_has_one_curve(self, el84) -> None:
        for overrides in ({"screen_bypass": False},
                          {"screen_resistor": None}):
            tab, result = self._rendered(el84, **overrides)
            try:
                named = self._named(tab)
                assert t("amp.legend_thd") in named
                assert t("amp.legend_thd_settled") not in named
                assert t("amp.legend_pout_settled") not in named
                assert len(tab.thd_pout_plot.power_view.addedItems) == 1
            finally:
                tab.close()


class TestToolsUseTheStage:
    """The buttons that sweep on their own must sweep the stage WITH
    its screen resistor."""

    @staticmethod
    def _host(el84, circuit: str, **screen: object) -> AmplifierController:
        model, points = el84
        engine = AmplifierEngine()
        engine.set_data(points, series_labels={}, srk=None,
                        is_triode=False, series_models={0: model})
        return window_of_tools(engine, AmpParams(
            ub=UB, ra=5.0, ug1_bias=-8.0, half_swing=4.0, circuit=circuit,
            pp_raa=8.0, ug2_filter=UG2_SCAN, series_id=0,
            sources=[MODEL_TYPE_KOREN], **screen), screen=UG2_SCAN)

    @pytest.mark.parametrize("bypass", [False, True])
    @pytest.mark.parametrize("circuit", sorted(SCREEN_RESISTOR_CIRCUITS))
    def test_auto_bias(
        self, el84, monkeypatch, circuit: str, bypass: bool,
    ) -> None:
        host = self._host(el84, circuit,
                          screen_resistor=RESISTOR_KOHM,
                          screen_supply=SUPPLY_V, screen_bypass=bypass)
        stages = stages_auto_q_weighs(monkeypatch, host)
        assert len(stages) > 10
        for stage in stages:
            assert isinstance(stage, CoupledStageModel)
            assert stage.screen_resistor == RESISTOR_KOHM
            assert stage.ug2_supply == SUPPLY_V
            assert stage.screen_bypassed is bypass

    @pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_SE_XFMR])
    def test_load_sweep(self, el84, monkeypatch, circuit: str) -> None:
        from lm19 import amp_engine
        host = self._host(el84, circuit,
                          screen_resistor=RESISTOR_KOHM,
                          screen_supply=SUPPLY_V)
        seen: Dict[str, object] = {}

        def fake(points, ub, **kwargs):
            seen.update(kwargs)
            return [{"ra": 4.4, "thd": 1.0}]

        # the button takes the load sweep of the engine
        monkeypatch.setattr(amp_engine, "sweep_ra", fake)
        host.optimize_ra()
        stage = seen["model"]
        assert isinstance(stage, CoupledStageModel)
        assert stage.screen_resistor == RESISTOR_KOHM
        assert stage.ug2_supply == SUPPLY_V
        assert seen["ug1_bias"] == -8.0
        assert seen["transformer"] is (circuit == CIRCUIT_SE_XFMR)


class TestWhatRunsWithoutTheResistorSaysSo:

    # rows as the load sweeps give them: each carries its own THD
    _ROWS = [{"ra": 4.0, "hd2": 2.0, "hd3": 1.0, "thd": math.hypot(2.0, 1.0),
              "pout_mw": 3000.0, "half_swing": 4.0},
             {"ra": 8.0, "hd2": 1.0, "hd3": 1.5, "thd": math.hypot(1.0, 1.5),
              "pout_mw": 4000.0, "half_swing": 4.0}]

    def _title(self, monkeypatch, **params: object) -> str:
        from app import ra_sweep_dialog
        titles: List[str] = []

        class _Dialog(QDialog):
            def exec(self) -> int:
                titles.append(self.windowTitle())
                return 0

        monkeypatch.setattr(ra_sweep_dialog, "QDialog", _Dialog)
        for sweep in ("sweep_ra", "sweep_ra_pp"):
            monkeypatch.setattr(f"lm19.amplifier.{sweep}",
                                lambda *a, **k: list(self._ROWS))
        ra_sweep_dialog.show_ra_sweep(
            None, [{"ua": 100.0, "ug1": -5.0, "ia": 20.0}], AmpParams(**params))
        assert len(titles) == 1
        return titles[0]

    @pytest.mark.parametrize("circuit", sorted(SCREEN_RESISTOR_CIRCUITS))
    def test_the_load_sweep_of_the_plot(
        self, monkeypatch, circuit: str,
    ) -> None:
        """It runs on the measured curves: no screen resistor there."""
        label = t("plot.Wl_no_screen_resistor")
        assert label in self._title(
            monkeypatch, circuit=circuit, screen_resistor=RESISTOR_KOHM)
        assert label not in self._title(monkeypatch, circuit=circuit)
