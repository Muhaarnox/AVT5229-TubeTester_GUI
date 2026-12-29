"""The plots of the amplifier tab: the distortion and the power of the stage
over its swing and over its load, and the front of the optimizer.

Each is read by a crosshair, and holds what it reads: a sweep the rows of one
source, the front its points.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import pyqtgraph as pg
from PySide6.QtCore import QPointF, Qt, Signal

from app.amplifier_report import method_label, source_label, why_no_load_sweep, why_no_swing_sweep
from app.plot_axes import EmptyPlot, numbers_in_the_unit_of_the_label
from app.plot_tooltip import PlotTooltip
from app.plotting.point_notes import PointNotes
from app.stage_text import (
    hd2_alone_mark, point_figures, point_takes, point_text, sweep_edge_mark,
)
from app.ui_theme import (
    COLOR_LEVEL_BAD, COLOR_LEVEL_GOOD, COLOR_LEVEL_WARN, COLOR_MUTED_TEXT, COLOR_POUT, COLOR_WHITE,
    source_color,
)
from i18n_setup import t
from lm19.amp_engine import (
    SOURCE_MEASUREMENTS, AmpParams, AnalysisResult, LoadSweep, SourceResult, resolve_hd_method,
)
from lm19.amplifier import ANODES_OF_A_PAIR, SCREENS_OF_A_PAIR, read_sweep_at, swing_over_the_card
from lm19.amplifier.constants import (
    CIRCUIT_CF, CIRCUIT_PP, CIRCUIT_SE, HD_METHOD_5POINT, HD_METHOD_DFT, MIN_SWING_V,
)
from lm19.amplifier.figures import KEY_IQ_TUBE_B
from lm19.constants import MW_PER_W
from lm19.label_formats import NO_VALUE, watts_text
from lm19.plot_style import (
    COLOR_GAIN, COLOR_HD4, COLOR_HD5, COLOR_OPT_PARETO, COLOR_PA, COLOR_PG2, COLOR_ZOUT, DEFAULT_GRID_ALPHA,
)

if TYPE_CHECKING:
    from PySide6.QtGui import QPen

    from lm19.optimizer import OptimizerResult, OptPoint

# ── module local constants ──
# why the load plot of a stage is empty: a stage whose load is not the
# anode load of one tube is not swept over it
NO_LOAD_SWEEP_NOTES = {
    CIRCUIT_PP: "amp.no_load_sweep_pair",
    CIRCUIT_CF: "amp.no_load_sweep_follower",
}
LEGEND_OFFSET = (30, 10)       # (x, y) pixel offset for plot legends
THICK_WIDTH_FACTOR = 1.33      # THD line width = base * this factor
DEFAULT_BASE_WIDTH = 2.0       # of a line, where nobody has set another
POUT_YRANGE_MARGIN = 1.1       # multiply max Pout by this for Y-range
THD_REF_LINE_PCT = 1.0         # horizontal reference line at 1% THD
_CROSSHAIR_Z = 1000            # over every curve
_MOVES_PER_S = 60              # how often the crosshair follows the mouse
# A curve of one point has no line to be seen by: it is marked.
LONE_POINT_SYMBOL = "o"
LONE_POINT_SIZE = 7
# Why the fourth and the fifth harmonic of a sweep are not on its plot: the method
# gives none at all, else (a polynomial) too few levels lay in every swing.
_NOT_READ_BY = {HD_METHOD_5POINT: "amp.legend_not_read_5point"}
_NOT_READ_OF_FEW_LEVELS = "amp.legend_not_read_few_levels"
# Pen style of the sustained-signal curves — one no other curve of the
# plot has: with one source HD2 is solid, with several it is dotted.
SETTLED_STYLE_ONE_SOURCE = Qt.PenStyle.DotLine
SETTLED_STYLE_SOURCES = Qt.PenStyle.DashDotDotLine
# Where the note of a point of the load plot is tied to it: along its width
# from its left edge (the note stands to the right of the point) to its
# right one, in proportion to the place of the point along the axis; by
# its bottom edge (the note stands above the point) or by its top one. A
# second note of the same point stands one note further on.
_NOTE_RIGHT_OF_POINT, _NOTE_LEFT_OF_POINT = 0, 1
_NOTE_ABOVE_POINT, _NOTE_BELOW_POINT = 1, 0
_NOTES_STACKED = 1
_MARK_SIZE = 10
# The least span the distance to a point of the front is measured by, W and %.
_LEAST_SPAN = 0.01


def _unread_as_gap(values: List[Optional[float]]) -> List[float]:
    """Figures nobody computed (None) — a harmonic a method did not read, a
    gain the curves did not give — as gaps in a curve drawn with
    ``connect="finite"``: a curve drawn through them would read them as
    zero."""
    return [math.nan if value is None else value for value in values]


def _harmonics_readout(row: Dict) -> str:
    """THD, HD2 and HD3 of a crosshair readout; a third harmonic the
    method did not read is a dash, and its THD says it is HD2 alone."""
    hd3 = row.get("hd3")
    hd3_text = NO_VALUE if hd3 is None else f"{hd3:.2f}%"
    return (f"THD={row.get('thd', 0):.2f}%{hd2_alone_mark(row, t)}<br>"
            f"HD2={row.get('hd2', 0):.2f}%  HD3={hd3_text}<br>")


# ── what the three have in common ──

class _CrosshairPlot(pg.PlotWidget):
    """A crosshair follows the mouse, and beside it stands what the plot reads
    there (``_read_at``)."""

    def __init__(self, title: str, left: str, bottom: str) -> None:
        super().__init__(title=title)
        self.setLabel("left", left)
        self.setLabel("bottom", bottom)
        self.showGrid(x=True, y=True, alpha=DEFAULT_GRID_ALPHA)
        self.addLegend(offset=LEGEND_OFFSET)
        # how wide a line is drawn, as the window has it set
        self.line_width: Callable[[], float] = lambda: DEFAULT_BASE_WIDTH
        self.readout = PlotTooltip(self)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self._put_the_crosshair()
        self._moves = pg.SignalProxy(self.scene().sigMouseMoved, rateLimit=_MOVES_PER_S, slot=self._on_moves)
        numbers_in_the_unit_of_the_label(self)
        # neither a swing, nor a load, nor a distortion is below zero
        self.setLimits(xMin=0.0, yMin=0.0)

    def _pen(self, color: str, style: Qt.PenStyle = Qt.PenStyle.SolidLine, *, thick: bool = False) -> "QPen":
        return pg.mkPen(color, style=style, width=self.line_width() * (THICK_WIDTH_FACTOR if thick else 1.0))

    def _mark(self, x: float, y: float, symbol: str, color: str, *, size: int = _MARK_SIZE,
              **more: object) -> None:
        self.plot([x], [y], pen=None, symbol=symbol, symbolSize=size, symbolBrush=pg.mkBrush(color),
                  symbolPen=pg.mkPen(COLOR_WHITE, width=1), **more)

    def _put_the_crosshair(self) -> None:
        """(clearing the plot takes it off as well)"""
        self._vline, self._hline = (
            pg.InfiniteLine(angle=angle, pen=pg.mkPen(COLOR_MUTED_TEXT, width=1)) for angle in (90, 0))
        for line in (self._vline, self._hline):
            line.setVisible(False)
            line.setZValue(_CROSSHAIR_Z)
            self.addItem(line, ignoreBounds=True)

    def _on_moves(self, moved: Tuple[QPointF]) -> None:
        """The last of the moves the proxy has held back."""
        self.on_mouse_moved(moved[0])

    def on_mouse_moved(self, pos: QPointF) -> None:
        view = self.getViewBox()
        inside = view.sceneBoundingRect().contains(pos)
        self._vline.setVisible(inside)
        self._hline.setVisible(inside)
        if not inside:
            self.readout.hide()
            return
        at = view.mapSceneToView(pos)
        x, y = at.x(), at.y()
        self._vline.setPos(x)
        self._hline.setPos(y)
        text = self._read_at(x, y)
        if text:
            self.readout.show_at(x, y, text)
        else:
            self.readout.hide()

    def _read_at(self, x: float, y: float) -> str:
        """What the plot reads at a point of its axes; "" — nothing."""
        raise NotImplementedError

    def _clicked_at(self, event: object) -> Optional[QPointF]:
        """Where on the axes the left button was clicked; None — it is another
        button, or beside the axes."""
        if event.button() != Qt.MouseButton.LeftButton:
            return None
        view, pos = self.getViewBox(), event.scenePos()
        return view.mapSceneToView(pos) if view.sceneBoundingRect().contains(pos) else None


@dataclass(frozen=True)
class _Look:
    """How the curves of a source are told apart: with one source by a colour
    each, with several by that of the source and the style of the line."""

    source: str             # the colour of the source; "" — it is the only one
    suffix: str = ""        # what its names in the legend end with

    def color(self, of_the_only_one: str) -> str:
        return self.source or of_the_only_one


class _SweepPlot(_CrosshairPlot):
    """The harmonics of the stage against one of its figures by the left axis,
    its power by the right one."""

    KEY = ""                # that figure in a row of the sweep

    def __init__(self, title: str, bottom: str) -> None:
        super().__init__(title, t("amp.axis_hd_thd_pct"), bottom)
        self.power_view = pg.ViewBox()
        self.scene().addItem(self.power_view)
        self.getAxis("right").linkToView(self.power_view)
        # the power is drawn against the X of the plot, not one of its own
        self.power_view.setXLink(self)
        self.getAxis("right").setLabel(t("amp.axis_pout_w"))
        self.showAxis("right")
        self.lay_the_power_over()
        self.getViewBox().sigResized.connect(self.lay_the_power_over)
        self._nothing = EmptyPlot(self)
        # The sweep the readout goes by, and the source it is of where several
        # are drawn: every figure shown carries its source.
        self.rows: List[Dict] = []
        self.source: Optional[str] = None
        # of which tubes the models among the sources are that come from the
        # reference (``AnalysisResult.reference_tubes``)
        self._reference_tubes: Mapping[str, str] = {}

    def lay_the_power_over(self) -> None:
        """Put the view of the right axis over the view of the plot. The X
        link lines the two up by their geometry on screen, and it did so while
        they still had different shapes: line them up again now that they have
        one."""
        main = self.getViewBox()
        self.power_view.setGeometry(main.sceneBoundingRect())
        self.power_view.linkedViewChanged(main, pg.ViewBox.XAxis)

    # ── the readout ──

    def row_at(self, x: float) -> Optional[Dict]:
        """The sweep at a point between its rows, as its curves are drawn."""
        return read_sweep_at(self.rows, self.KEY, x)

    def _read_at(self, x: float, _y: float) -> str:
        row = self.row_at(x)
        return self.readout_text(x, row) if row else ""

    def readout_text(self, x: float, row: Dict) -> str:
        """The figures of ``row`` in words, under the name of the source where
        several are drawn: the crosshair follows ONE sweep."""
        whose = (f"<b>[{source_label(self.source, self._reference_tubes)}]</b><br>"
                 if self.source else "")
        return (f"{whose}{self._where(x)}<br>{_harmonics_readout(row)}"
                f"Pout={watts_text(row.get('pout_mw', 0))}W")

    def _where(self, x: float) -> str:
        """The place on the axis, by its name."""
        raise NotImplementedError

    # ── drawing ──

    def _begin(self, result: AnalysisResult) -> None:
        """Take the last stage off. The curves of a sweep are of the stage
        WITHOUT feedback whatever is set on the panel, and with feedback on the
        axis says so."""
        # (the readout is of the curves it was read off: it leaves with them)
        self.readout.hide()
        self.clear()
        self.power_view.clear()
        self._put_the_crosshair()
        with_feedback = bool(result.params and result.params.nfb_db)
        self.setLabel("left", t("amp.axis_hd_thd_pct_no_nfb" if with_feedback else "amp.axis_hd_thd_pct"))
        self.rows, self.source, self._reference_tubes = [], None, dict(result.reference_tubes)

    def is_of_nothing(self, why: str = "") -> None:
        """Nothing is left of the last stage; ``why`` there is no other one."""
        self.readout.hide()
        self.clear()
        self.power_view.clear()
        self._nothing.say(why)
        self.rows, self.source, self._reference_tubes = [], None, {}

    def _go_by(self, name: str, result: AnalysisResult, sweep_of: Callable[[SourceResult], List[Dict]]) -> None:
        """The readout goes by the sweep of the source ``name``."""
        self.rows = list(sweep_of(result.per_source[name]))
        self.source = name if len(result.per_source) > 1 else None

    def _look_of(self, name: str, result: AnalysisResult) -> _Look:
        if len(result.per_source) == 1:
            return _Look("")
        return _Look(source_color(name), f" [{source_label(name, result.reference_tubes)}]")

    def _draw_the_harmonics(self, rows: List[Dict], look: _Look, *, with_hd45: bool, method: str,
                            **mark: object) -> List[float]:
        """HD2, HD3 and the THD of a source, and the fourth and the fifth where
        they are wanted and ``method`` read them. Every level drawn."""
        x = [row[self.KEY] for row in rows]
        hd2 = [row["hd2"] for row in rows]
        hd3 = _unread_as_gap([row["hd3"] for row in rows])
        thd = [row["thd"] for row in rows]
        if look.source:
            self.plot(x, hd2, pen=self._pen(look.source, Qt.PenStyle.DotLine), name=f"HD2%{look.suffix}")
            self.plot(x, hd3, pen=self._pen(look.source, Qt.PenStyle.DashDotLine), name=f"HD3%{look.suffix}",
                      connect="finite")
        else:
            self.plot(x, hd2, pen=self._pen(COLOR_LEVEL_BAD), name=t("amp.legend_hd2"))
            self.plot(x, hd3, pen=self._pen(COLOR_LEVEL_GOOD), name=t("amp.legend_hd3"), connect="finite")
        self.plot(x, thd, pen=self._pen(look.color(COLOR_LEVEL_WARN), thick=True),
                  name=t("amp.legend_thd") + look.suffix, **mark)
        drawn = hd2 + hd3 + thd
        if with_hd45:
            for key, name_key, color in (("hd4", "amp.legend_hd4", COLOR_HD4), ("hd5", "amp.legend_hd5", COLOR_HD5)):
                # (the fourth one of a pair of tubes alike is zero: it is there to be seen)
                drawn += self._draw_if_any(rows, look, key, name_key, color, zero_too=True)
                if all(row.get(key) is None for row in rows):
                    self.plot([], [], pen=None, name=t(_NOT_READ_BY.get(method, _NOT_READ_OF_FEW_LEVELS),
                                                       name=t(name_key)) + look.suffix)
        return drawn

    def _draw_if_any(self, rows: List[Dict], look: _Look, key: str, name_key: str, color: str, *,
                     style: Qt.PenStyle = Qt.PenStyle.SolidLine, unit: float = 1.0,
                     zero_too: bool = False) -> List[float]:
        """A figure of the rows, in units of ``unit``, that is not zero all
        along - unless that says something, ``zero_too`` -, under the name of
        ``name_key``; what was drawn of it. A row where nobody read it is a gap: at
        zero the curve said that the stage has none."""
        read = [row.get(key) for row in rows]
        values = _unread_as_gap([None if value is None else value / unit for value in read])
        if not any(value > 0 or (zero_too and value == 0) for value in values):
            return []
        self.plot([row[self.KEY] for row in rows], values, pen=self._pen(color, style),
                  name=t(name_key) + look.suffix, connect="finite")
        return values

    def _draw_the_power(self, rows: List[Dict], pen: "QPen", name: str, curve: type, **mark: object) -> float:
        """The power of the rows by the right axis; the most of it, W."""
        watts = [row["pout_mw"] / MW_PER_W for row in rows]
        self.power_view.addItem(curve([row[self.KEY] for row in rows], watts, pen=pen, **mark))
        # (the items of the second axis do not appear in the legend)
        self.plot([], [], pen=pen, name=name)
        return max(watts, default=0.0)

    def _fit_the_power(self, most_w: float) -> None:
        if most_w > 0:
            self.power_view.setRange(yRange=(0, most_w * POUT_YRANGE_MARGIN))

    def _line_at(self, pos: float, color: str, style: Qt.PenStyle, *, angle: float) -> None:
        self.addItem(pg.InfiniteLine(pos=pos, angle=angle, pen=pg.mkPen(color, width=1, style=style)))


# ── over the swing ──

class SwingPlot(_SweepPlot):
    """THD and Pout against the swing at the grid."""

    KEY = "half_swing"

    def __init__(self) -> None:
        super().__init__(t("amp.thd_vs_amplitude"), t("amp.half_swing_v"))

    def _where(self, x: float) -> str:
        return f"{t('amp.opt_col_swing')}={x:.1f}V"

    def draw(self, result: AnalysisResult, held_to: Callable[[str], Optional[AmpParams]]) -> None:
        """The swing sweeps of an analysis; ``held_to`` — the settings with the
        limits the figures of a source stand beside."""
        self._begin(result)
        swept = {name: sr for name, sr in result.per_source.items() if sr.sweep_amp}
        if not swept:
            self._nothing.say(_said_of_each(
                result, "amp.no_swing_sweep", why_no_swing_sweep,
                lambda sr: LoadSweep(left_out=sr.amp_left_out)))
            return
        self._nothing.has_curves()
        # the crosshair goes by the first source that has a sweep (one that
        # could not be computed has none)
        self._go_by(next(iter(swept)), result, lambda sr: sr.sweep_amp)

        most_w = 0.0
        for name, sr in swept.items():
            most_w = max(most_w, self._draw_a_source(result, name, sr))
            if result.circuit == CIRCUIT_PP:
                self._mark_the_swings_over_the_card(result, sr, held_to(result.pp_source))
        self._fit_the_power(most_w)
        swing = result.params.half_swing
        if swing and swing >= MIN_SWING_V:
            self._line_at(swing, COLOR_MUTED_TEXT, Qt.PenStyle.DotLine, angle=90)
        self._line_at(THD_REF_LINE_PCT, COLOR_MUTED_TEXT, Qt.PenStyle.DashLine, angle=0)

    def _draw_a_source(self, result: AnalysisResult, name: str, sr: SourceResult) -> float:
        """The sweep of a source, and the one of its stage settled under the
        signal. The largest power drawn, W."""
        rows, look = sr.sweep_amp, self._look_of(name, result)
        power = look.color(COLOR_POUT)
        self._draw_the_harmonics(rows, look, with_hd45=result.params.show_hd45,
                                 method=_method_of_the_sweeps(result, name, sr),
                                 **self._mark_of_a_lone_point(rows, look.color(COLOR_LEVEL_WARN)))
        most_w = self._draw_the_power(
            rows, self._pen(power, Qt.PenStyle.DashLine), t("amp.legend_pout") + look.suffix,
            pg.PlotDataItem, **self._mark_of_a_lone_point(rows, power))
        return max(most_w, self._draw_the_settled(sr.sweep_amp_settled, look))

    def _mark_of_a_lone_point(self, rows: List[Dict], color: str) -> Dict[str, object]:
        """What a curve of one point is drawn with besides its pen."""
        swings = [row[self.KEY] for row in rows]
        if max(swings) > min(swings):
            return {}
        return dict(symbol=LONE_POINT_SYMBOL, symbolSize=LONE_POINT_SIZE,
                    symbolBrush=pg.mkBrush(color), symbolPen=None)

    def _draw_the_settled(self, rows: List[Dict], look: _Look) -> float:
        """The amplitude sweep of a stage SETTLED under its signal (a
        bypassed screen resistor under a sustained signal), in a pen
        style of its own, next to the sweep of the stage at rest: where
        the two part, the screen starts to sag. Returns the largest
        power drawn, W."""
        if not rows:
            return 0.0
        style = SETTLED_STYLE_SOURCES if look.source else SETTLED_STYLE_ONE_SOURCE
        self.plot([row[self.KEY] for row in rows], [row["thd"] for row in rows],
                  pen=self._pen(look.color(COLOR_LEVEL_WARN), style, thick=True),
                  name=t("amp.legend_thd_settled") + look.suffix)
        return self._draw_the_power(rows, self._pen(look.color(COLOR_POUT), style),
                                    t("amp.legend_pout_settled") + look.suffix, pg.PlotCurveItem)

    def _mark_the_swings_over_the_card(self, result: AnalysisResult, sr: SourceResult,
                                       held_to: Optional[AmpParams]) -> None:
        """A line at the swing from which the anode of a tube of the pair takes
        more than its card allows, and one for its screen: in class AB they are
        hotter at work than at rest, and the curves went on past that without a
        word."""
        if held_to is None:
            return
        rest_ma = [(result.pp_dist or {}).get(key) for key in ("iq_per_tube", KEY_IQ_TUBE_B)]
        anodes_mw = [None if ma is None else result.load_line.rest_power_mw(ma) for ma in rest_ma]
        for limits, electrodes, at_rest_mw, color, name in (
                ((held_to.pa_max, held_to.pa_max_b), ANODES_OF_A_PAIR, anodes_mw, COLOR_PA, "Pa max"),
                ((held_to.pg2_max, held_to.pg2_max_b), SCREENS_OF_A_PAIR, (sr.pg2_mw, sr.pg2_b_mw), COLOR_PG2, "Pg2 max")):
            of_a, of_b = (watts * MW_PER_W for watts in limits)
            swing = swing_over_the_card(sr.sweep_amp, (of_a, of_b or of_a), electrodes, tuple(at_rest_mw))
            if swing is None:
                continue
            self._line_at(swing, color, Qt.PenStyle.DotLine, angle=90)
            self.plot([], [], pen=pg.mkPen(color, width=1, style=Qt.PenStyle.DotLine),
                      name=t("amp.legend_over_the_card", limit=name, swing=f"{swing:.1f}") if swing > 0.0
                      else t("amp.legend_over_the_card_at_rest", limit=name))


def _method_of_the_sweeps(result: AnalysisResult, name: str, sr: SourceResult) -> str:
    """The method the sweeps of the source ``name`` are made by."""
    method = resolve_hd_method(result.params.hd_method, name)
    if result.circuit == CIRCUIT_PP or (method == HD_METHOD_DFT and name == SOURCE_MEASUREMENTS):
        # (measured curves have no spectrum to take: 5-point reads them)
        return sr.method_used
    return method


def _said_of_each(result: AnalysisResult, empty: str, why: Callable[[LoadSweep], str],
                  swept: Callable[[SourceResult], LoadSweep]) -> str:
    """What an empty plot says: an empty one reads as a broken one.
    ``empty`` — the text of the sweep it is of; ``why`` — in words, from
    what became of its points (``swept``), the reason a source has no
    figures and the method its sweeps are made by. Each source under its
    name where there are several."""
    pair = result.circuit == CIRCUIT_PP
    sources = list(result.per_source.items())
    said = []
    for name, sr in sources:
        error, figures = ((result.pp_dist_error, None) if pair
                          else (sr.dist_error, sr.dist_error_params))
        text = t(empty, reason=why(replace(
            swept(sr), dist_error=error, dist_error_params=figures,
            method=_method_of_the_sweeps(result, name, sr))))
        said.append(text if len(sources) == 1 else
                    f"{source_label(name, result.reference_tubes)}: {text}")
    return "\n".join(said)


# ── over the load ──

class LoadPlot(_SweepPlot):
    """HD and Pout against the load of the anode; a click on it picks one."""

    KEY = "ra"

    clicked = Signal(float)         # the load clicked, kOhm

    def __init__(self) -> None:
        super().__init__(t("amp.hd_vs_ra"), t("amp.axis_ra_kohm"))
        self._notes = PointNotes(self)
        self._legend_x = LEGEND_OFFSET[0]
        self.scene().sigMouseClicked.connect(self._on_clicked)

    def _where(self, x: float) -> str:
        return f"Ra={x:.1f} kΩ"

    def readout_text(self, x: float, row: Dict) -> str:
        parts = [super().readout_text(x, row)]
        # (a figure a row there did not compute is a dash; a pair has none)
        if "gain" in row or any("gain" in other for other in self.rows):
            gain, zout = (NO_VALUE if value is None else f"{value:.1f}"
                          for value in (row.get("gain"), row.get("zout")))
            parts.append(f"<br>Gain={gain}  Zout={zout}")
        if "pa_mw" in row:
            parts.append(f"<br>Pa={row['pa_mw'] / MW_PER_W:.2f}W")
        return "".join(parts)

    def _on_clicked(self, event: object) -> None:
        """The load is picked off the curves, and a plot without any has none
        to offer."""
        at = self._clicked_at(event) if self.rows else None
        if at is not None and at.x() > 0:
            self.clicked.emit(at.x())

    def draw(self, result: AnalysisResult, held_to: Callable[[str], Optional[AmpParams]]) -> None:
        """The load sweeps of an analysis; ``held_to`` — the settings with the
        limits the figures of a source stand beside."""
        self._begin(result)
        swept = {name: sr for name, sr in result.per_source.items() if sr.sweep_ra}
        if not swept:
            # (a stage that is not swept over it has a reason of its own)
            note = NO_LOAD_SWEEP_NOTES.get(result.circuit)
            self._nothing.say(t(note) if note else _said_of_each(
                result, "msg.Ra_sweep_empty", why_no_load_sweep,
                lambda sr: LoadSweep(left_out=sr.ra_left_out, unread=sr.ra_unread)))
            return
        self._nothing.has_curves()

        # what the axes hold, for the notes: every level by the left one, and
        # the loads of every curve drawn and of the line of the panel
        levels: List[float] = []
        loads = [row["ra"] for sr in swept.values() for row in sr.sweep_ra]
        most_w = 0.0
        for name, sr in swept.items():
            look = self._look_of(name, result)
            levels += self._draw_the_harmonics(sr.sweep_ra, look, with_hd45=result.params.show_hd45,
                                               method=_method_of_the_sweeps(result, name, sr))
            most_w = max(most_w, self._draw_the_power(
                sr.sweep_ra, self._pen(look.color(COLOR_POUT), Qt.PenStyle.DashLine),
                t("amp.legend_pout") + look.suffix, pg.PlotCurveItem))
            if result.params.show_gzp:
                levels += self._draw_gain_zout_pa(sr.sweep_ra, look, held_to(name))
        self._fit_the_power(most_w)
        if result.circuit not in NO_LOAD_SWEEP_NOTES:
            # the anode load of a single tube: a pair and a follower
            # have loads of their own, and a mark at a value their
            # analysis does not read would point at nothing
            self._line_at(result.params.ra, COLOR_MUTED_TEXT, Qt.PenStyle.DotLine, angle=90)
            loads.append(result.params.ra)

        # The least THD and the most power are marked on the curve of the source
        # the tools compute with — the one "Optimize Ra" picks its load from (on
        # another curve the mark and the button disagree); where that one has no
        # load sweep, of the first that has.
        self._go_by(result.tools_source if result.tools_source in swept else next(iter(swept)),
                    result, lambda sr: sr.sweep_ra)
        self.mark_the_extremes(loads, [level for level in levels if math.isfinite(level)])

    def _draw_gain_zout_pa(self, rows: List[Dict], look: _Look, held_to: Optional[AmpParams]) -> List[float]:
        """The small-signal figures and the dissipation of the anode, by the
        left axis as well, with the limit of that; every level drawn."""
        dashed = Qt.PenStyle.DashLine
        drawn: List[float] = []
        for key, name_key, color in (("gain", "amp.legend_gain", COLOR_GAIN), ("zout", "amp.legend_zout", COLOR_ZOUT)):
            drawn += self._draw_if_any(rows, look, key, name_key, color, style=dashed)
        watts = self._draw_if_any(rows, look, "pa_mw", "amp.legend_pa", COLOR_PA, style=dashed, unit=MW_PER_W)
        drawn += watts
        if watts and held_to is not None and held_to.pa_max > 0:
            self._line_at(held_to.pa_max, COLOR_PA, Qt.PenStyle.DotLine, angle=0)
            drawn.append(held_to.pa_max)
        return drawn

    # ── the marks ──

    def mark_the_extremes(self, loads: Sequence[float], levels: Sequence[float]) -> None:
        """Mark the least THD and the most power of the sweep the readout goes
        by, each with a note.

        ``loads`` — the loads the axis holds (every curve drawn, the
        line of the load of the panel), ``levels`` — what the left
        axis holds: a note stands where the axes leave it room (by the
        loads of one curve a note ran off the plot, and a note always
        above, or always below, its point ran off at the top or the
        bottom). The two notes of one point stand one over the other. That
        is the side each is best at: in the way of the other note or of the
        legend it goes to another one, once the plot has a size
        (:class:`PointNotes`).
        """
        first, last = min(loads), max(loads)
        middle = (min(levels) + max(levels)) / 2.0
        # (the extremes come from ONE source of those drawn, not from them all)
        tag = f"\n[{source_label(self.source, self._reference_tubes)}]" if self.source else ""

        def side(ra: float) -> float:
            """Where along its width a note is tied to its point: as far
            as the point stands along the axis — to the right of a point
            at the left end, to the left at the right end, in proportion
            between. A note narrower than the plot then stays inside it
            wherever its point is; by halves, a note wider than the room
            beside a point near the middle ran off the plot."""
            if last <= first:
                return (_NOTE_RIGHT_OF_POINT + _NOTE_LEFT_OF_POINT) / 2.0
            return _NOTE_RIGHT_OF_POINT + (
                _NOTE_LEFT_OF_POINT - _NOTE_RIGHT_OF_POINT) * (
                    (ra - first) / (last - first))

        def height(level: float) -> int:
            """Above a point in the lower half of the left axis, below one
            in the upper half."""
            return _NOTE_ABOVE_POINT if level < middle else _NOTE_BELOW_POINT

        def where(row: Dict) -> str:
            """(an extreme at the end of the drawn loads is no extreme found:
            the note says so)"""
            return f"\nRa={row['ra']:.1f}{sweep_edge_mark(self.rows, row, 'ra', t)}{tag}"

        least = min(self.rows, key=lambda row: row["thd"])
        self._mark(least["ra"], least["thd"], "o", COLOR_LEVEL_GOOD)
        least_height = height(least["thd"])
        least_note = pg.TextItem(f"min THD {least['thd']:.2f}%{hd2_alone_mark(least, t)}{where(least)}",
                                 color=COLOR_LEVEL_GOOD, anchor=(side(least["ra"]), least_height))
        least_note.setPos(least["ra"], least["thd"])
        self.addItem(least_note)

        # (of the most power it is the THD that is marked: the power itself is
        # by the other axis)
        most = max(self.rows, key=lambda row: row["pout_mw"])
        self._mark(most["ra"], most["thd"], "s", COLOR_POUT)
        most_height = height(most["thd"])
        if most["ra"] == least["ra"]:
            # one point, two notes: this one stands beyond the other
            most_height = least_height + (
                _NOTES_STACKED if least_height == _NOTE_ABOVE_POINT
                else -_NOTES_STACKED)
        most_note = pg.TextItem(f"max Pout {watts_text(most['pout_mw'])}W{where(most)}",
                                color=COLOR_POUT, anchor=(side(most["ra"]), most_height))
        most_note.setPos(most["ra"], most["thd"])
        self._seat_the_legend([(row["ra"] <= (first + last) / 2.0, row["thd"]) for row in (least, most)], middle)
        self.addItem(most_note)
        self._notes.put([least_note, most_note])

    def _seat_the_legend(self, marks: List[Tuple[bool, float]], middle: float) -> None:
        """Put the legend into the upper corner with the more
        room: on the left, where the other plots have theirs, unless a mark
        stands high there — the most power is mostly given at the least load —
        and higher than on the right. ``marks`` — of each, whether it stands on
        the left, and its level; ``middle`` — that of the axis."""
        on_the_left, on_the_right = (
            max((level for left, level in marks if left is side), default=-math.inf)
            for side in (True, False))
        x, y = LEGEND_OFFSET
        side = -x if on_the_left >= middle and on_the_left > on_the_right else x
        if side != self._legend_x:
            # (only then: one the user has moved stays where it was put)
            self._legend_x = side
            self.getPlotItem().legend.setOffset((side, y))


# ── the front of the optimizer ──

class FrontPlot(_CrosshairPlot):
    """THD against Pout of the points of a run; a click picks one of its front."""

    # The clicked OptPoint itself: applying it has to reproduce the
    # optimizer's numbers, so it travels whole — a tuple of picked
    # fields is one forgotten field away from another stage (a 43%-tap
    # optimum applied with a stale tap spin shows different THD/Pout).
    clicked = Signal(object)

    def __init__(self) -> None:
        super().__init__(t("amp.pareto_title"), t("amp.axis_thd_pct"), t("amp.axis_pout_pareto_w"))
        # the front that can be picked from
        self.points: List["OptPoint"] = []
        # the circuit of the stage it is of
        self.circuit: str = CIRCUIT_SE
        self.scene().sigMouseClicked.connect(self._on_clicked)

    def _read_at(self, x: float, y: float) -> str:
        nearest = self.nearest_to(x, y)
        if nearest is None:
            return ""
        return "<br>".join((
            f"<b>{point_figures(nearest, self.circuit, t)}</b>",
            point_text(nearest, self.circuit, t, separator="<br>"),
            point_takes(nearest, t),
            t("amp.opt_method_used", method=method_label(nearest.hd_method))))

    def _on_clicked(self, event: object) -> None:
        at = self._clicked_at(event)
        nearest = self.nearest_to(at.x(), at.y()) if at is not None else None
        if nearest is not None:
            self.clicked.emit(nearest)

    def nearest_to(self, watts: float, thd: float) -> Optional["OptPoint"]:
        """The point of the front nearest to one of the axes, by the share of
        what the front spans along each; None — there is no front."""
        if not self.points:
            return None
        powers = [point.pout_mw for point in self.points]
        levels = [point.thd for point in self.points]
        by_power = max((max(powers) - min(powers)) / MW_PER_W, _LEAST_SPAN)
        by_level = max(max(levels) - min(levels), _LEAST_SPAN)
        return min(self.points, key=lambda point: (
            ((point.pout_mw / MW_PER_W - watts) / by_power) ** 2 + ((point.thd - thd) / by_level) ** 2))

    def is_of_nothing(self) -> None:
        """The points belong to a stage or to data that are no longer on the
        panel, and a click on one would apply it there."""
        self.points = []
        self._take_the_last_off()

    def _take_the_last_off(self) -> None:
        self.readout.hide()
        self.clear()
        self._put_the_crosshair()

    def draw(self, result: "OptimizerResult", thd_cap: float) -> None:
        """The points of a run and its fronts. ``thd_cap`` — the THD limit the
        run was held to, percent (0 — none): drawn as a line, so that the plot
        shows why the front ends where it does."""
        self._take_the_last_off()
        self._draw_the_grid(result.grid_points)
        if thd_cap > 0.0:
            pen = self._pen(COLOR_LEVEL_BAD, Qt.PenStyle.DashLine)
            self.addItem(pg.InfiniteLine(pos=thd_cap, angle=0, pen=pen), ignoreBounds=True)
            # named in the legend: at the top of the plot, where the limit
            # stands, a name on the line itself was under the legend
            self.plot([], [], pen=pen, name=t("amp.pareto_thd_cap", cap=f"{thd_cap:g}"))
        if result.pareto_front:
            self._draw_a_front(result.pareto_front, COLOR_LEVEL_GOOD, "amp.legend_pareto", symbol="o", size=6,
                               edge=0.5, pen=self._pen(COLOR_LEVEL_GOOD, Qt.PenStyle.DashLine))
        if result.refined_pareto:
            self._draw_a_front(result.refined_pareto, COLOR_OPT_PARETO, "amp.legend_refined_pareto", symbol="d",
                               size=8, edge=1, pen=self._pen(COLOR_OPT_PARETO, thick=True))
        self.points = list(result.refined_pareto or result.pareto_front)
        for best, color, name in ((result.best, COLOR_LEVEL_WARN, "amp.legend_best"),
                                  (result.refined, COLOR_OPT_PARETO, "amp.legend_refined")):
            if best:
                self._mark(best.pout_mw / MW_PER_W, best.thd, "star", color, size=14, name=t(name))

    @staticmethod
    def _places(points: Sequence["OptPoint"]) -> Tuple[List[float], List[float]]:
        return [point.pout_mw / MW_PER_W for point in points], [point.thd for point in points]

    def _draw_the_grid(self, points: Sequence["OptPoint"]) -> None:
        """What the run has tried: grey, and crossed out where it is outside
        the limits."""
        valid = [point for point in points if point.valid]
        if valid:
            self.plot(*self._places(valid), pen=None, symbol="o", symbolSize=4,
                      symbolBrush=pg.mkBrush(COLOR_MUTED_TEXT), symbolPen=None)
        invalid = [point for point in points if not point.valid]
        if invalid:
            # Points that fail the constraints are shown where the view
            # reaches them and do not set it: the scale is that of the
            # points one can pick.
            self.addItem(pg.PlotDataItem(
                *self._places(invalid), pen=None, symbol="x", symbolSize=4,
                symbolBrush=pg.mkBrush(COLOR_LEVEL_BAD),
                symbolPen=pg.mkPen(COLOR_LEVEL_BAD, width=0.5)), ignoreBounds=True)

    def _draw_a_front(self, points: Sequence["OptPoint"], color: str, name: str, *, symbol: str, size: int,
                      edge: float, pen: "QPen") -> None:
        self.plot(*self._places(points), pen=pen, symbol=symbol, symbolSize=size, symbolBrush=pg.mkBrush(color),
                  symbolPen=pg.mkPen(COLOR_WHITE, width=edge), name=t(name))
