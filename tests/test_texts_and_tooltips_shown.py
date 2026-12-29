"""Texts are shown the way they were written.

A tooltip written as plain text ran in one line across the screen; the
title "Source & Data" lost its ampersand to the mnemonic of Qt; the
mark of the current load stood on the load plot of stages that do not
read that load.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple
from unittest.mock import MagicMock

import pyqtgraph as pg
import pytest

from PySide6.QtCore import QEvent, QPoint, QPointF
from PySide6.QtGui import QHelpEvent, Qt
from PySide6.QtWidgets import (
    QApplication,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QToolTip,
    QWidget,
)
from pytestqt.qtbot import QtBot

from app.amp_control_panel import AmpControlPanel
from app.collapsible import CollapsibleGroup
from app.amplifier_tab import AmplifierTab, source_label
from app.main import WrappedToolTips, configure_application, wrapped_tooltip
from app.main_window import MainWindow
from i18n_setup import available_locales, locale_override, t, translator_for
from lm19.amp_engine import AmpParams, AnalysisResult, SourceResult
from lm19.amplifier import (
    CathodeFollowerLoadLine,
    PushPullLoadLine,
    ResistiveLoadLine,
    TransformerLoadLine,
)
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
)
from lm19.constants import MODEL_TYPE_KOREN, MODEL_TYPES, SOURCE_MEASUREMENTS
from lm19.optimizer import OptimizerResult, OptPoint
from tests._main_window import window_after_a_run

pytestmark = [pytest.mark.smoke_ui]

# ── module local constants ──
LOCALES_DIR = Path(__file__).resolve().parents[1] / "locales"
ANODE_LOAD_KOHM = 7.5
REFERENCE_LOCALE = "en"
SOURCES = [SOURCE_MEASUREMENTS, *sorted(MODEL_TYPES)]
# the words of the candidate list the status and the readouts reuse
WORD_SWING = "amp.opt_col_swing"
WORD_CLASS = "amp.opt_col_class"
WORD_TAP = "amp.opt_col_ul_tap"
WORD_CATHODE = "amp.opt_col_cathode"
STATUS_WORDS = (WORD_SWING, WORD_CLASS, WORD_TAP, WORD_CATHODE)
# tooltips that had one line: the name of the value and nothing on
# what it does or how to choose it
EXPLAINED_TIPS = ("ra_tip", "ug1_tip", "ra_dc_tip", "nfb_enable_tip",
                  "nfb_spin_tip", "opt_ra_tip")


# ── tooltips ──────────────────────────────────────────────────────────

class TestPlainTooltipsAreWrapped:

    def test_plain_text_becomes_rich_text_that_says_the_same(self) -> None:
        shown = wrapped_tooltip("Ub < 300 V & more\nsecond line")
        assert Qt.mightBeRichText(shown)
        assert "Ub &lt; 300 V &amp; more<br>second line" in shown

    def _tip_event(self) -> QHelpEvent:
        return QHelpEvent(QEvent.Type.ToolTip, QPoint(1, 1), QPoint(10, 10))

    def test_the_filter_shows_a_plain_tooltip_wrapped(
            self, qapp: QApplication,
            monkeypatch: pytest.MonkeyPatch) -> None:
        shown: List = []
        monkeypatch.setattr(QToolTip, "showText",
                            lambda *args: shown.append(args))
        button = QPushButton()
        button.setToolTip("a plain explanation\nof two paragraphs")
        assert WrappedToolTips().eventFilter(button, self._tip_event())
        assert len(shown) == 1
        # where the cursor is on the screen, not inside the widget
        assert shown[0][0] == QPoint(10, 10)
        assert shown[0][1] == wrapped_tooltip(button.toolTip())
        assert shown[0][2] is button
        # what the widget carries is not rewritten
        assert button.toolTip() == "a plain explanation\nof two paragraphs"

    def test_rich_text_and_no_tooltip_are_left_to_qt(
            self, qapp: QApplication,
            monkeypatch: pytest.MonkeyPatch) -> None:
        shown: List = []
        monkeypatch.setattr(QToolTip, "showText",
                            lambda *args: shown.append(args))
        rich, bare = QLabel(), QLabel()
        rich.setToolTip("<b>already</b> rich")
        tips = WrappedToolTips()
        assert not tips.eventFilter(rich, self._tip_event())
        assert not tips.eventFilter(bare, self._tip_event())
        assert shown == []

    @staticmethod
    def _table() -> QTableWidget:
        """Two cells and two headings, with a tooltip each but the last, and
        one of a rich text."""
        table = QTableWidget(2, 2)
        table.setHorizontalHeaderLabels(["A", "B"])
        table.horizontalHeaderItem(0).setToolTip("what the column is")
        for row, text in enumerate(("a plain explanation\nof two lines", "<b>rich</b>")):
            item = QTableWidgetItem("126*")
            item.setToolTip(text)
            table.setItem(row, 0, item)
        table.setItem(0, 1, QTableWidgetItem("no tooltip"))
        table.resize(400, 200)
        table.show()
        return table

    @staticmethod
    def _ask_at(watched: QWidget, pos: QPoint) -> bool:
        return WrappedToolTips().eventFilter(
            watched, QHelpEvent(QEvent.Type.ToolTip, pos, QPoint(10, 10)))

    def test_a_cell_and_a_heading_have_theirs_wrapped(
            self, qapp: QApplication,
            monkeypatch: pytest.MonkeyPatch) -> None:
        """Their texts are in the model and the table itself has none: the
        notes of the history ran in one line of 1500 pixels."""
        shown: List = []
        monkeypatch.setattr(QToolTip, "showText",
                            lambda *args: shown.append(args))
        table = self._table()
        cells, header = table.viewport(), table.horizontalHeader()

        def middle(row: int, column: int) -> QPoint:
            return table.visualItemRect(table.item(row, column)).center()

        assert self._ask_at(cells, middle(0, 0))
        assert shown.pop() == (QPoint(10, 10),
                               wrapped_tooltip("a plain explanation\nof two lines"), cells)
        # rich text and a cell without a tooltip are left to Qt
        assert not self._ask_at(cells, middle(1, 0))
        assert not self._ask_at(cells, middle(0, 1))
        assert not self._ask_at(cells, QPoint(cells.width() - 1, cells.height() - 1))

        def over(section: int) -> QPoint:
            return QPoint(header.sectionViewportPosition(section)
                          + header.sectionSize(section) // 2, header.height() // 2)

        assert self._ask_at(header.viewport(), over(0))
        assert shown.pop()[1] == wrapped_tooltip("what the column is")
        assert not self._ask_at(header.viewport(), over(1))
        assert shown == []

    def test_a_part_of_a_table_that_is_no_cell_has_its_own(
            self, qapp: QApplication,
            monkeypatch: pytest.MonkeyPatch) -> None:
        """The frame of the headings is a child of the table, like the
        viewport the cells are drawn on."""
        shown: List = []
        monkeypatch.setattr(QToolTip, "showText",
                            lambda *args: shown.append(args))
        table = self._table()
        header = table.horizontalHeader()
        header.setToolTip("the headings")
        assert self._ask_at(header, QPoint(5, 5))
        assert shown.pop()[1] == wrapped_tooltip("the headings")

    def test_the_tooltip_of_the_table_itself_is_not_that_of_its_cells(
            self, qapp: QApplication,
            monkeypatch: pytest.MonkeyPatch) -> None:
        """Around its cells a table is a widget like any other."""
        shown: List = []
        monkeypatch.setattr(QToolTip, "showText",
                            lambda *args: shown.append(args))
        table = self._table()
        table.setToolTip("the whole table")
        assert self._ask_at(table, QPoint(1, 1))
        assert shown.pop()[1] == wrapped_tooltip("the whole table")
        bare = QHeaderView(Qt.Orientation.Horizontal)       # ... and one without a model
        assert not self._ask_at(bare.viewport(), QPoint(1, 1))

    def test_other_events_pass(self, qapp: QApplication) -> None:
        button = QPushButton()
        button.setToolTip("plain")
        assert not WrappedToolTips().eventFilter(
            button, QEvent(QEvent.Type.Enter))

    def test_the_application_gets_the_filter(self) -> None:
        application = MagicMock()
        configure_application(application)
        (installed,) = [
            call.args[0] for call in
            application.installEventFilter.call_args_list
            if isinstance(call.args[0], WrappedToolTips)]
        # kept alive by the application it serves
        assert application.wrapped_tooltips is installed

class TestAListOfQuantitiesSaysWhatIsChosenInIt:

    @pytest.mark.parametrize("name", ["curves_y_combo", "curves_x_combo"])
    def test_its_tooltip_goes_with_the_choice(self, window: MainWindow, name: str) -> None:
        combo = getattr(window, name)
        told = []
        for index in reversed(range(combo.count())):
            combo.setCurrentIndex(index)
            told.append(combo.toolTip())
            assert told[-1] == combo.itemData(index, Qt.ItemDataRole.ToolTipRole)
        assert all(told) and len(set(told)) == combo.count()


# ── titles ────────────────────────────────────────────────────────────

class TestAGroupTitleShowsItsAmpersand:

    def test_the_title_of_the_source_section(self, qapp: QApplication) -> None:
        panel = AmpControlPanel()
        written = t("amp.section_source")
        titles = [group.title() for group in panel.findChildren(CollapsibleGroup)]
        assert written.replace("&", "&&") in titles
        if "&" in written:
            assert written not in titles


# ── texts ─────────────────────────────────────────────────────────────

class TestTextsOfThePanel:

    def _amp(self, locale: str) -> dict:
        return json.loads((LOCALES_DIR / f"{locale}.json").read_text(
            encoding="utf-8"))["amp"]

    def test_the_pair_load_names_both_loads_of_a_tube(self) -> None:
        """Raa/4 is what a tube works into once its partner is cut
        off; in class A it is Raa/2."""
        for path in sorted(LOCALES_DIR.glob("*.json")):
            text = self._amp(path.stem)["pp_raa_tip"]
            assert "Raa/2" in text and "Raa/4" in text, path.name

    @pytest.mark.parametrize("key", EXPLAINED_TIPS)
    def test_a_tooltip_says_more_than_the_name_of_its_value(
            self, key: str) -> None:
        for path in sorted(LOCALES_DIR.glob("*.json")):
            assert "\n" in self._amp(path.stem)[key], (path.name, key)

    def test_the_two_range_rows_have_names_of_their_own(
            self, qapp: QApplication) -> None:
        for path in sorted(LOCALES_DIR.glob("*.json")):
            amp = self._amp(path.stem)
            assert (amp["ul_sweep_custom_label"]
                    != amp["cathode_sweep_range_label"]), path.name
        panel = AmpControlPanel()
        assert panel.sweeps._ul_custom_label.text() == (
            t("amp.ul_sweep_custom_label") + ":")
        assert panel.sweeps._cathode_sweep_label.text() == (
            t("amp.cathode_sweep_range_label") + ":")


# ── a source by its label ─────────────────────────────────────────────

def _sweep_rows() -> SourceResult:
    return SourceResult(
        sweep_amp=[{"half_swing": swing, "hd2": 1.0, "hd3": 0.5,
                    "thd": 1.1 + swing * 0.1, "pout_mw": 100.0 * swing}
                   for swing in (2.0, 4.0, 6.0)],
        sweep_ra=[{"ra": load, "hd2": 1.0, "hd3": 0.5,
                   "thd": 1.2 + load * 0.1, "pout_mw": 500.0 * load}
                  for load in (2.0, 5.0, 8.0)])


def _two_sources() -> AnalysisResult:
    return AnalysisResult(
        per_source={SOURCE_MEASUREMENTS: _sweep_rows(),
                    MODEL_TYPE_KOREN: _sweep_rows()},
        params=AmpParams())


class TestASourceIsNamedByItsLabel:

    @pytest.mark.parametrize("source", SOURCES)
    def test_no_label_is_the_code(self, source: str) -> None:
        assert source_label(source) and source_label(source) != source

    def test_the_legends_of_both_plots(self, qapp: QApplication) -> None:
        tab = AmplifierTab()
        tab.render(_two_sources())
        labels = [source_label(source)
                  for source in (SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN)]
        for plot in (tab.thd_pout_plot, tab.hd_ra_plot):
            names = [item.name() for item in plot.listDataItems()
                     if item.name()]
            for label in labels:
                assert any(name.endswith(f" [{label}]") for name in names), (
                    label, names)
            for code in (SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN):
                assert not any(f"[{code}]" in name for name in names), names


# ── the words of the status and of the readouts ───────────────────────

def _another_language(key: str) -> str:
    """A locale that has a word of its own for ``key``."""
    reference = translator_for(REFERENCE_LOCALE)(key)
    for locale in available_locales():
        if translator_for(locale)(key) != reference:
            return locale
    pytest.fail(f"no locale translates {key}")


def _point(**changed: float) -> OptPoint:
    fields = dict(ub=300.0, ug2=250.0, ug1=-11.0, ra=8.0, thd=3.5,
                  hd2=1.0, hd3=0.5, pout_mw=11000.0, pa_mw=10500.0,
                  ia_0=36.0, ua_0=300.0, amp_class="AB", max_swing=9.0,
                  half_swing=9.0, ul_tap=0.43, cathode_winding=0.125)
    fields.update(changed)
    return OptPoint(**fields)


class _UnderTheCursor:
    """A view whose cursor stands on the point of ``_point``."""

    @staticmethod
    def sceneBoundingRect() -> MagicMock:
        return MagicMock(contains=lambda _pos: True)

    @staticmethod
    def mapSceneToView(_pos: object) -> MagicMock:
        return MagicMock(x=lambda: 11.0, y=lambda: 3.5)


class TestTheWordsOfTheStatusComeFromTheLocale:

    def _finished_status(self) -> str:
        host = window_after_a_run()
        point = _point()
        host.optimizer._on_finished(
            OptimizerResult(grid_points=[point], best=point))
        return host.panel.optimizer.set_status.call_args[0][0]

    def _pareto_readout(self) -> str:
        tab = AmplifierTab()
        tab.pareto_plot.points = [_point()]
        tab.pareto_plot.getViewBox = lambda: _UnderTheCursor()
        tab.pareto_plot.on_mouse_moved((None,))
        return tab.pareto_plot.readout.text()

    @pytest.mark.parametrize("key", STATUS_WORDS)
    def test_the_status_of_a_finished_run(
            self, qapp: QApplication, key: str) -> None:
        locale = _another_language(key)
        with locale_override(locale):
            status = self._finished_status()
        assert translator_for(locale)(key) in status, status

    @pytest.mark.parametrize("key", STATUS_WORDS)
    def test_the_readout_of_a_pareto_point(
            self, qapp: QApplication, key: str) -> None:
        locale = _another_language(key)
        with locale_override(locale):
            readout = self._pareto_readout()
        assert translator_for(locale)(key) in readout, readout

    def test_the_readout_of_the_amplitude_plot(
            self, qapp: QApplication) -> None:
        locale = _another_language(WORD_SWING)
        tab = AmplifierTab()
        with locale_override(locale):
            readout = tab.thd_pout_plot.readout_text(
                3.0, {"thd": 1.0, "hd2": 0.5, "hd3": 0.2, "pout_mw": 900.0})
        assert translator_for(locale)(WORD_SWING) + "=3.0V" in readout


# ── the mouse over the plots of the tab ───────────────────────────────

class TestTheMouseOverAPlotOfTheTab:
    """From the signal of the scene to the crosshair and the box beside it."""

    @pytest.mark.parametrize("plot, at, told", [
        ("thd_pout_plot", (4.0, 1.5), "THD=1.50%"),
        ("hd_ra_plot", (5.0, 1.7), "THD=1.70%"),
        ("pareto_plot", (11.0, 3.5), "THD=3.50%")])
    def test_the_crosshair_and_the_readout_follow_it(
            self, qapp: QApplication, qtbot: QtBot, plot: str,
            at: Tuple[float, float], told: str) -> None:
        tab = AmplifierTab()
        tab.resize(1000, 500)
        tab.render(_result(CIRCUIT_SE))
        if plot == "pareto_plot":
            points = [_point(), _point(pout_mw=8000.0, thd=2.0)]
            tab.render_pareto(OptimizerResult(
                grid_points=points, pareto_front=points, best=points[0]))
        with qtbot.waitExposed(tab):
            tab.show()
        qapp.processEvents()    # the layout gives the plots their place
        widget = getattr(tab, plot)
        lines, box = (widget._vline, widget._hline), widget.readout
        assert box.isHidden() and not any(line.isVisible() for line in lines)
        widget.scene().sigMouseMoved.emit(
            widget.getViewBox().mapViewToScene(QPointF(*at)))
        qtbot.waitUntil(lambda: not box.isHidden())
        assert tuple(line.value() for line in lines) == pytest.approx(at, rel=1e-3)
        assert all(line.isVisible() for line in lines)
        assert told in box.text()


# ── the mark of the current load ──────────────────────────────────────

def _result(circuit: str, *, swept: bool = True) -> AnalysisResult:
    line = {
        CIRCUIT_SE: ResistiveLoadLine(250.0, ANODE_LOAD_KOHM),
        CIRCUIT_SE_XFMR: TransformerLoadLine(250.0, ANODE_LOAD_KOHM, 0.2),
        CIRCUIT_PP: PushPullLoadLine(250.0, 8.0),
        CIRCUIT_CF: CathodeFollowerLoadLine(250.0, 3.0, 10.0),
    }[circuit]
    return AnalysisResult(
        per_source={SOURCE_MEASUREMENTS: (
            _sweep_rows() if swept else SourceResult())},
        load_line=line, circuit=circuit,
        params=AmpParams(circuit=circuit, ra=ANODE_LOAD_KOHM))


def _load_marks(tab: AmplifierTab) -> List[pg.InfiniteLine]:
    return [item for item in tab.hd_ra_plot.getPlotItem().items
            if isinstance(item, pg.InfiniteLine) and item.angle == 90
            and item is not tab.hd_ra_plot._vline
            and item.value() == ANODE_LOAD_KOHM]


class TestTheMarkOfTheCurrentLoad:

    @pytest.mark.parametrize("circuit, marked", [
        (CIRCUIT_SE, True), (CIRCUIT_SE_XFMR, True),
        (CIRCUIT_PP, False), (CIRCUIT_CF, False)])
    def test_it_stands_where_the_stage_reads_that_load(
            self, qapp: QApplication, circuit: str, marked: bool) -> None:
        tab = AmplifierTab()
        tab.render(_result(circuit))
        assert bool(_load_marks(tab)) is marked


# ── an empty load plot ────────────────────────────────────────────────

NOTE_PAIR = "amp.no_load_sweep_pair"
NOTE_FOLLOWER = "amp.no_load_sweep_follower"
NOTES = (NOTE_PAIR, NOTE_FOLLOWER)


def _texts_on_the_load_plot(tab: AmplifierTab) -> List[str]:
    return [item.textItem.toPlainText()
            for item in tab.hd_ra_plot.getPlotItem().items
            if isinstance(item, pg.TextItem)]


class TestAnEmptyLoadPlotSaysWhy:

    @pytest.mark.parametrize("circuit, key", [
        (CIRCUIT_PP, NOTE_PAIR), (CIRCUIT_CF, NOTE_FOLLOWER)])
    def test_the_note_of_its_stage(
            self, qapp: QApplication, circuit: str, key: str) -> None:
        tab = AmplifierTab()
        tab.render(_result(circuit, swept=False))
        assert _texts_on_the_load_plot(tab) == [t(key)]
        assert not _load_marks(tab)

    def test_a_drawn_sweep_carries_no_note(self, qapp: QApplication) -> None:
        tab = AmplifierTab()
        tab.render(_result(CIRCUIT_SE))
        shown = _texts_on_the_load_plot(tab)
        assert shown and not {t(key) for key in NOTES} & set(shown)

    def test_one_swept_source_of_two_is_drawn(
            self, qapp: QApplication) -> None:
        result = _result(CIRCUIT_SE, swept=False)
        result.per_source[MODEL_TYPE_KOREN] = _sweep_rows()
        tab = AmplifierTab()
        tab.render(result)
        assert not {t(key) for key in NOTES} & set(
            _texts_on_the_load_plot(tab))
        assert tab.hd_ra_plot.listDataItems()

    def test_the_sweep_of_the_stage_before_is_forgotten(
            self, qapp: QApplication) -> None:
        """Its readout followed the cursor over the empty plot."""
        tab = AmplifierTab()
        tab.render(_two_sources())
        assert tab.hd_ra_plot.rows and tab.hd_ra_plot.source
        tab.render(_result(CIRCUIT_PP, swept=False))
        assert tab.hd_ra_plot.rows == []
        assert tab.hd_ra_plot.source is None
