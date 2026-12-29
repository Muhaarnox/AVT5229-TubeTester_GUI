"""Amplifier design analysis tab — plots only.

Controls live in ``AmpControlPanel``, computation lives in ``AmplifierEngine``.
This tab receives an ``AnalysisResult``, has it drawn on its plots
(``app.amp_plots``) and told in words (``app.amp_results_text``).
"""
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Callable, List, Mapping, Optional, Sequence, Tuple

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QDoubleSpinBox, QSplitter, QStackedWidget, QVBoxLayout, QWidget

from app.amp_plots import FrontPlot, LoadPlot, SwingPlot
from app.amp_results_text import results_html, source_shown
from app.amplifier_report import analysis_error_html, source_label, warning_text
from i18n_setup import t
from lm19.amp_engine import AmpParams, AnalysisResult

if TYPE_CHECKING:
    from lm19.config import LampConfig
    from lm19.optimizer import OptimizerResult

# ── module local constants ──
SPLITTER_INITIAL = [500, 500]  # initial splitter sizes
# the pages of the left side
_SWING_PAGE, _FRONT_PAGE = 0, 1


class AmplifierTab(QWidget):
    """Amplifier design analysis sub-tab — plots only.

    Placed as a tab in plot_tabs: on the left the swing sweep or the front of
    the optimizer, on the right the load sweep.
    """

    ra_clicked = Signal(float)      # a load picked on the load plot
    pareto_clicked = Signal(object)     # a point picked on the front, whole (an OptPoint)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        # the names of the series on the plots by their numbers, as the lists
        # of the window give them
        self.names_of_series: Callable[[], Mapping[int, str]] = dict
        # the cards of the tube a model of the reference is of, and the tube
        # whose limits the settings of an analysis hold (``set_cards``)
        self._cards_of_a_model: "Callable[[str], Sequence[LampConfig]]" = lambda _model: ()
        self._tube_of_the_limits: Callable[[], str] = lambda: ""

        self.thd_pout_plot = SwingPlot()
        self.pareto_plot = FrontPlot()
        self.hd_ra_plot = LoadPlot()
        self.hd_ra_plot.clicked.connect(self.ra_clicked)
        self.pareto_plot.clicked.connect(self.pareto_clicked)
        self._left_stack = QStackedWidget()
        self._left_stack.addWidget(self.thd_pout_plot)
        self._left_stack.addWidget(self.pareto_plot)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._left_stack)
        splitter.addWidget(self.hd_ra_plot)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes(SPLITTER_INITIAL)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)
        layout.addWidget(splitter, stretch=1)

    def set_line_width_spin(self, spin: QDoubleSpinBox) -> None:
        """Draw the lines as wide as the main UI spinbox says."""
        for plot in (self.thd_pout_plot, self.pareto_plot, self.hd_ra_plot):
            plot.line_width = spin.value

    # ── whose limits ──

    def set_cards(self, cards_of_a_model: "Callable[[str], Sequence[LampConfig]]",
                  tube_of_the_limits: Callable[[], str]) -> None:
        """Where the limits of a tube are found: the cards of the tube a model
        of the reference is of (``cards_of_a_model``), and the tube whose
        limits an analysis is given ("" — not known)."""
        self._cards_of_a_model = cards_of_a_model
        self._tube_of_the_limits = tube_of_the_limits

    def _held_to(self, result: AnalysisResult, source: str) -> Tuple[Optional[AmpParams], str]:
        """The settings of an analysis with the limits the figures of a source
        stand beside, and what is to be said of whose they are.

        A model of the reference may be of another tube than the stage: 61 W
        of a KT88 beside the 12 W of the EL84 it was laid over read as five
        times too much. Its figures are held to its own card."""
        params, tube = result.params, result.reference_tubes.get(source, "")
        held_to = self._tube_of_the_limits()
        if params is None or not tube or not held_to:
            return params, ""
        cards = self._cards_of_a_model(tube)
        if held_to in (card.tube_type for card in cards):
            return params, ""
        if not cards or not cards[0].pa_max:
            return params, t("amp.limits_not_of_the_model", tube=held_to, model=tube)
        return (replace(params, pa_max=cards[0].pa_max, pg2_max=cards[0].pig2_max or 0.0),
                t("amp.limits_of_the_model", tube=cards[0].tube_type))

    # ── an analysis ──

    def render(self, result: AnalysisResult) -> str:
        """Render analysis result on plots and return results HTML.

        Supports multi-source overlay: each source gets a distinct color
        on the plots. Results show a comparison table for 2+ sources.

        Args:
            result: AnalysisResult from AmplifierEngine.analyze().

        Returns:
            HTML string for the results label.
        """
        # (a front stays only while the panel shows the circuit it is of: the
        # window drops that of any other)
        self.pareto_plot.circuit = result.circuit
        if result.error or not result.per_source:
            why = self.format_results_html(result)
            self._clear_the_sweeps(why)
            return why

        def held_to(source: str) -> Optional[AmpParams]:
            return self._held_to(result, source)[0]

        self.thd_pout_plot.draw(result, held_to)
        self.hd_ra_plot.draw(result, held_to)
        return self.format_results_html(result)

    def format_results_html(self, result: AnalysisResult) -> str:
        """Results HTML WITHOUT touching the plots.

        The PDF export rebuilds this text under the report language
        (``i18n_setup.locale_override``) — re-rendering the plots there
        would flip the on-screen legend language as a side effect.
        """
        if result.error:
            return analysis_error_html(result.error, result.error_params)
        if not result.per_source:
            return t("amp.no_data")
        held_to, whose = self._held_to(result, source_shown(result))
        return results_html(result, held_to, whose, self.names_of_series)

    def collect_warnings(self, result: AnalysisResult) -> List[str]:
        """Localized warning strings from all sources of an analysis run —
        feeds the main-window status-bar indicator (the results panel only
        renders the formatted source's block)."""
        several = len(result.per_source) > 1
        return [(f"[{source_label(name, result.reference_tubes)}] " if several else "") + warning_text(warning)
                for name, sr in result.per_source.items() for warning in sr.warnings]

    def clear(self) -> None:
        """Nothing is analysed: both sweeps are taken off the plots."""
        self._clear_the_sweeps()

    def _clear_the_sweeps(self, why: str = "") -> None:
        """Nothing is left of the last stage; ``why`` there is no other one."""
        self.thd_pout_plot.is_of_nothing(why)
        self.hd_ra_plot.is_of_nothing(why)

    # ── the front of the optimizer ──

    def render_pareto(self, result: "OptimizerResult", thd_cap: float = 0.0) -> None:
        """Draw the points of a run of the optimizer and switch to them;
        ``thd_cap`` — the THD limit it was held to, percent (0 — none)."""
        self.pareto_plot.draw(result, thd_cap)
        self._turn_to(_FRONT_PAGE)

    def _turn_to(self, page: int) -> None:
        """Switch QStackedWidget page and fix geometry.

        QStackedWidget doesn't resize the new page when the parent
        widget is not visible (e.g. tab not active). Force resize.
        """
        self._left_stack.setCurrentIndex(page)
        self._left_stack.currentWidget().resize(self._left_stack.size())

    def clear_pareto(self) -> None:
        """Switch back to THD vs Amplitude plot."""
        self._turn_to(_SWING_PAGE)

    def forget_pareto(self) -> None:
        """Take the optimizer result off the plot."""
        self.pareto_plot.is_of_nothing()
        self.clear_pareto()

    def show_pareto(self) -> bool:
        """Switch to the Pareto plot; ``False`` — there is no front to show,
        and the plot stays what it was."""
        if not self.pareto_plot.points:
            return False
        self._turn_to(_FRONT_PAGE)
        return True
