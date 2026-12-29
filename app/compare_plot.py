"""The curves of the measurements ticked in the Compare tab, and the panel of the
screen levels beside them."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from html import escape
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Set, Tuple

import pyqtgraph as pg
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QPen
from PySide6.QtWidgets import QCheckBox, QGroupBox, QHBoxLayout, QPushButton, QScrollArea, QVBoxLayout, QWidget

from app.compare_words import legend_names
from app.curve_marker import CurveMarker
from app.plotting.curve_labels import CurveLabels, LabelAsk
from app.plotting.legend import screens_text, styled_legend
from app.plotting.line_plot import JoinedCurves
from app.ui_theme import apply_tight
from app.widget_factory import fit_button_width, make_double_spinbox
from i18n_setup import t
from lm19.constants import UG1_ROUND, UG2_ROUND
from lm19.curve_data import FIELDS_COMPARE, _cluster_nominal, _nominal_key, build_compare_curves
from lm19.label_formats import NO_VALUE, curve_end_label, format_label
from lm19.measurements import is_entry_triode, is_ug2_track_mode
from lm19.plot_look import LABEL_DETAIL_UNIT
from lm19.plot_style import COLOR_ZONE, DEFAULT_GRID_ALPHA, DEFAULT_LINE_WIDTH, LEVEL_DASHES
from lm19.plotting.grids import grid_level_names, grid_nominals, grid_steps_of

if TYPE_CHECKING:
    from app.compare_table import ShownRow

log = logging.getLogger(__name__)

# ── module local constants ──
# The panel of the screen levels: its width, and that of its two buttons, in a
# language whose words are short.
UG2_PANEL_W = 80
UG2_PANEL_BUTTON_W = 30
_UG2_PANEL_BUTTON_H = 20
_LINE_WIDTH_FIELD_W = 60
# A legend of more lines goes in two columns: seven screen levels and the lamps
# took half the height of the plot from the curves.
_LEGEND_LINES_IN_ONE_COLUMN = 5
# The view fitted to the curves leaves this much round them (the plot makes it
# more in a narrow window): the names of those that end at the last anode
# voltage stand there.
_ROOM_ROUND_THE_CURVES = 0.045
# The dots of the measured points.
_SYMBOL_PX = 4


def _level_pen(color: str, width: float, dashes: Sequence[float]) -> QPen:
    """The pen of the curves of one screen level (:data:`LEVEL_DASHES`)."""
    return (pg.mkPen(color, width=width, dash=list(dashes)) if dashes
            else pg.mkPen(color, width=width))


def _ug2_of(point: Dict) -> float:
    return round(point.get("ug2", 0.0), UG2_ROUND)


class ScreenLevels(QGroupBox):
    """The screen levels of the curves on the plot, each with a tick: those
    without one are not drawn."""

    changed = Signal()

    def __init__(self) -> None:
        super().__init__("Ug2")
        # nominal Ug2 → checked, of every level met: one that comes back
        # is as it was left
        self.checked: Dict[float, bool] = {}
        layout = QVBoxLayout(self)
        apply_tight(layout)
        buttons = QHBoxLayout()
        for text, tip, checked in ((t('health.All'), 'tip.Compare_ug2_all', True),
                                   (NO_VALUE, 'tip.Compare_ug2_none', False)):
            button = QPushButton(text)
            button.setToolTip(t(tip))
            fit_button_width(button, at_least=UG2_PANEL_BUTTON_W)
            button.setFixedHeight(_UG2_PANEL_BUTTON_H)
            button.clicked.connect(lambda _on=False, checked=checked: self.check_all(checked))
            buttons.addWidget(button)
        layout.addLayout(buttons)
        # as wide as its two buttons: "All" is twice as long in some languages
        margins = layout.contentsMargins()
        self.setFixedWidth(max(UG2_PANEL_W, buttons.sizeHint().width() + margins.left() + margins.right()))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        inside = QWidget()
        self._boxes = QVBoxLayout(inside)
        apply_tight(self._boxes)
        self._boxes.addStretch(1)
        scroll.setWidget(inside)
        layout.addWidget(scroll, 1)

    def offer(self, levels: Sequence[float]) -> None:
        """The levels of what is drawn now, a new one ticked."""
        while self._boxes.count() > 1:
            item = self._boxes.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for level in levels:
            box = QCheckBox(f"{format_label('ug2_value', level)} {t('common.V')}")
            box.setChecked(self.checked.setdefault(level, True))
            # Connect AFTER setChecked to avoid triggering replot
            box.toggled.connect(lambda checked, level=level: self._on_toggled(level, checked))
            self._boxes.insertWidget(self._boxes.count() - 1, box)      # before stretch

    def _on_toggled(self, level: float, checked: bool) -> None:
        if self.checked.get(level) != checked:
            self.checked[level] = checked
            self.changed.emit()

    def check_all(self, checked: bool) -> None:
        self.checked = dict.fromkeys(self.checked, checked)
        self.changed.emit()


@dataclass(frozen=True)
class _Tube:
    """A measurement on the plot."""
    entry: Dict
    points: List[Dict]
    color: str
    is_triode: bool
    is_track: bool              # its screen followed the anode

    @property
    def has_levels(self) -> bool:
        """Its screen was stepped, or held, by itself."""
        return not (self.is_triode or self.is_track)


class ComparePlot(QObject):
    """The plot with its legend, its names of curves and its marker, the levels
    beside it and the width of the lines."""

    # the same measurements are to be drawn otherwise
    asked_anew = Signal()

    def __init__(self, marker_lock_px: int, ug1_cluster_thr: float, ug2_cluster_thr: float) -> None:
        super().__init__()
        self._ug1_cluster_thr = ug1_cluster_thr
        self._ug2_cluster_thr = ug2_cluster_thr
        # the measurements the plot shows, and the points of theirs that are
        # drawn, each with whose it is
        self.drawn: List[Dict] = []
        self.points: List[Dict] = []
        self.legend: Optional[pg.LegendItem] = None
        self.line_width = make_double_spinbox(
            min_val=0.5, max_val=5.0, value=DEFAULT_LINE_WIDTH,
            step=0.5, fixed_width=_LINE_WIDTH_FIELD_W,
            tooltip_key='tip.Compare_line_width',
            on_change=lambda _width: self.asked_anew.emit(),
        )
        self.levels = ScreenLevels()
        self.levels.changed.connect(self.asked_anew)
        self.plot = pg.PlotWidget(title=t('plot.Compare_Ia_vs_Ua'))
        self.plot.setLabel("left", t('plot.Ia_mA'))
        self.plot.setLabel("bottom", t('plot.Ua_V'))
        self.plot.showGrid(x=True, y=True, alpha=DEFAULT_GRID_ALPHA)
        self.marker = CurveMarker(self.plot, fields=FIELDS_COMPARE, lock_px=marker_lock_px)
        self.end_labels = CurveLabels(self.plot)
        self.plot.getPlotItem().getViewBox().setDefaultPadding(_ROOM_ROUND_THE_CURVES)

    def draw(self, shown: Sequence[ShownRow]) -> None:
        """These measurements, each in its colour."""
        self.plot.clear()
        self.end_labels.clear()
        self.marker.reattach()
        self._empty_the_legend()
        tubes = [_Tube(one.entry, one.entry["points"], one.color, is_entry_triode(one.entry),
                       is_ug2_track_mode(one.entry, one.entry["points"])) for one in shown]
        self.drawn = [tube.entry for tube in tubes]

        levels = _cluster_nominal(
            sorted({_ug2_of(point) for tube in tubes if tube.has_levels for point in tube.points}),
            threshold=self._ug2_cluster_thr)
        # a solid line beside them is a tube without screen levels, where
        # there is one on the plot
        dashes = LEVEL_DASHES if all(tube.has_levels for tube in tubes) else LEVEL_DASHES[1:]
        styles = {level: dashes[at % len(dashes)] for at, level in enumerate(levels)}
        self.levels.offer(levels)
        enabled = {level for level in levels if self.levels.checked[level]}

        self._fill_the_legend(tubes, levels, styles, enabled)
        asks = [ask for turn, tube in enumerate(tubes)
                for ask in self._draw_the_curves(turn, tube, levels, styles, enabled)]
        # every curve asks to be named, and those there is room for are: a
        # name at the curves of one screen level alone was taken for that of
        # its neighbours, and the names lay one on another
        self.end_labels.label_curves(asks, lambda chosen: self.end_labels.add(
            *chosen.ask.end, chosen.text, chosen.ask.color, rank=chosen.rank))
        self.end_labels.avoid(self.legend)

        self.points = self._points_drawn(tubes, levels, enabled)
        self.marker.set_curves(build_compare_curves(
            self.points, ug1_cluster_thr=self._ug1_cluster_thr, ug2_cluster_thr=self._ug2_cluster_thr))

    # ── the legend ──

    def _empty_the_legend(self) -> None:
        """Reuse ONE legend across replots: pyqtgraph's addLegend()
        returns the existing legend object WITHOUT re-attaching it,
        so a remove-then-addLegend cycle leaves the legend detached
        from the scene (invisible) from the second replot onward.
        plot.clear() has already dropped entries of removed curves;
        clear() sweeps the remaining [],[] legend stubs."""
        if self.legend is None:
            self.legend = styled_legend(self.plot.getPlotItem())
            return
        try:
            self.legend.clear()
        except RuntimeError as exc:
            # Qt wrapper already deleted (C++ side gone) — a visible
            # deviation, so WARNING; recreate from scratch.
            log.warning("Compare legend lost, recreating: %s", exc)
            self.plot.getPlotItem().legend = None
            self.legend = styled_legend(self.plot.getPlotItem())

    def _fill_the_legend(self, tubes: Sequence[_Tube], levels: Sequence[float],
                         styles: Dict[float, Sequence[float]], enabled: Set[float]) -> None:
        """LAMPS by color (solid pen, one line per measurement) + Ug2 levels by
        line STYLE in neutral gray: levels coloured with a lamp that has them
        would conflate both axes and leave the lamps identifiable only via the
        table.

        A line of the legend names the LAMP — the name of a measurement
        is free text, and every unsaved scan is called the same. Every
        checked measurement gets a line of its own (each has a colour
        of its own): those that read alike are told apart by their
        section, then by their name, then by their turn."""
        width = self.line_width.value()
        for tube, name in zip(tubes, legend_names([tube.entry for tube in tubes])):
            self.plot.plot([], [], pen=pg.mkPen(tube.color, width=width), name=escape(name))
        if len(levels) > 1:
            # A level unchecked in the panel draws no curves
            # — listing its style would advertise absent data. The
            # styles still cover all levels, so they stay
            # stable while toggling.
            for level in (level for level in levels if level in enabled):
                self.plot.plot([], [], pen=_level_pen(COLOR_ZONE, width, styles[level]),
                               name=screens_text([level]))
        self.legend.setColumnCount(2 if len(self.legend.items) > _LEGEND_LINES_IN_ONE_COLUMN else 1)

    # ── the curves ──

    def _draw_the_curves(self, turn: int, tube: _Tube, levels: List[float],
                         styles: Dict[float, Sequence[float]], enabled: Set[float]) -> List[LabelAsk]:
        """A curve for each grid voltage of a tube - and each level of its
        screen, where that stood by itself; what they ask to be called.

        (They carry NO legend name: its lines are made apart.) Those of a level
        are one line."""
        grids = grid_nominals(tube.points, self._ug1_cluster_thr)
        names = grid_level_names(tube.points, grids, grid_steps_of(tube.entry.get("data")))
        own_levels = (_cluster_nominal(sorted(set(map(_ug2_of, tube.points))), threshold=self._ug2_cluster_thr)
                      if tube.has_levels else [])
        curves: Dict[Tuple[float, Optional[float]], List[Dict]] = {}
        for point in tube.points:
            curves.setdefault((
                _nominal_key(round(point.get("ug1", 0.0), UG1_ROUND), grids),
                _nominal_key(_ug2_of(point), own_levels) if tube.has_levels else None), []).append(point)
        asks: List[LabelAsk] = []
        lines: Dict[Optional[float], JoinedCurves] = {}
        for (grid, level), points in curves.items():
            if level is not None:
                # Filter membership and line style operate on GLOBAL cluster
                # nominals: a per-entry nominal inside the cluster threshold
                # of a global level (e.g. 251.5 vs 250.0) must land in the
                # same bucket — otherwise the curve is silently dropped by
                # the panel and its style diverges from the legend.
                level = _nominal_key(level, levels)
                if level not in enabled:
                    continue
            if len(points) < 2:
                continue
            points = sorted(points, key=lambda point: point["ua"])
            lines.setdefault(level, JoinedCurves()).add(
                [point["ua"] for point in points], [point["ia"] for point in points], _SYMBOL_PX)
            asks.append(self._ask_of(turn, names[grid], points[-1], tube.color, level))
        for level, line in lines.items():
            line.put_on(self.plot, pen=_level_pen(tube.color, self.line_width.value(), styles.get(level, ())),
                        symbol="o", symbolBrush=tube.color)
        return asks

    @staticmethod
    def _ask_of(turn: int, ug1: float, last: Dict, color: str, level: Optional[float]) -> LabelAsk:
        """What a curve asks to be called at its end: its grid voltage - and,
        the uppermost of its tube at a screen ``level``, that level."""
        volts = t("common.V")
        return LabelAsk(
            turn, curve_end_label(ug1, detail=LABEL_DETAIL_UNIT, volts=volts), level,
            (last["ua"], last["ia"]), color,
            naming_text=curve_end_label(ug1, level, LABEL_DETAIL_UNIT, volts))

    @staticmethod
    def _points_drawn(tubes: Sequence[_Tube], levels: List[float], enabled: Set[float]) -> List[Dict]:
        """What the marker snaps to. Curves whose screen followed the anode are
        DRAWN without the levels (their Ug2 varies with Ua): left out by them
        here, they would be passed over by the marker."""
        drawn: List[Dict] = []
        for turn, tube in enumerate(tubes):
            lamp_id = tube.entry.get("lamp_id", "")
            whose = {
                "lamp_id": lamp_id,
                "lamp_type": tube.entry.get("lamp_type", ""),
                "_is_triode": tube.is_triode,
                "_is_track": tube.is_track,
                "_grid_steps": grid_steps_of(tube.entry.get("data")),
                "_entry_idx": turn,
                "_entry_name": tube.entry.get("name") or lamp_id or f"#{turn}",
            }
            drawn += [{**point, **whose} for point in tube.points
                      if not tube.has_levels or _nominal_key(_ug2_of(point), levels) in enabled]
        return drawn
