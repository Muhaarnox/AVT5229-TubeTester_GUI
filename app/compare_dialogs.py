"""The windows of the Compare tab over measurements ticked in it: how far two of
them are apart, and how a lamp has changed from one to the next."""

from __future__ import annotations

from html import escape
from typing import Dict, List, Optional, Sequence, Tuple

import pyqtgraph as pg
from PySide6.QtWidgets import QDialog, QLabel, QMessageBox, QVBoxLayout, QWidget

from app.match_words import apart_text
from app.plotting import PlotRenderer
from app.plotting.fitted_title import FittedTitle
from app.plotting.legend import LEGEND_MODE_KEYS
from app.plotting.renderer import DELTA_IN_MA, DELTA_IN_PERCENT
from app.ui_theme import COLOR_MID_GRAY, SERIES_PALETTE, STYLE_BOLD_LABEL, trend_label_font
from i18n_setup import t
from lm19.label_formats import (
    DAY_LENGTH, MINUS_SIGN, NO_VALUE, PARTS_SEPARATOR, format_label, warned, when_text,
)
from lm19.plot_style import DEFAULT_GRID_ALPHA
from lm19.plotting.grids import GridSteps, grid_steps_of
from lm19.quality import (
    DELTA_SHARE_FROM_MA, DELTA_SHARE_STEP_PCT, AgingPoint, compute_matching, compute_matching_curves,
)
from lm19.tube_matching import DOUBT_TOLD_PCT, curve_points, has_curves, why_nothing_shared

# ── module local constants ──
_DIALOG_SIZE = (700, 500)
# How much of a time stamp is its date, and its date with the minute; the room
# the trend of a lamp leaves round its points for them.
_ROOM_FOR_DATES = 0.1
# What shows a colour in a line of text.
_COLOR_MARK = "\N{BLACK SQUARE}"
# Screens that followed the anode this far apart, volts, were set alike.
_ONE_OFFSET_V = 5.0

# The connection a measurement was taken in: its mode, how far off the anode its
# screen followed it, and the section of a double tube.
_Connection = Tuple[Optional[str], Optional[float], Optional[int]]


def _colors_told(names: Dict[str, str]) -> str:
    """What each colour of the plots of a window is of, in a line of it: a
    legend on a plot this low hides a good part of the curves."""
    return " &nbsp; ".join(f"<span style='color:{color}'><b>{_COLOR_MARK}</b></span> {escape(name)}"
                           for color, name in names.items())


def _dialog(parent: QWidget, title: str) -> Tuple[QDialog, QVBoxLayout]:
    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    dialog.resize(*_DIALOG_SIZE)
    return dialog, QVBoxLayout(dialog)


# ── two measurements ──

def show_delta_of_two(parent: QWidget, one: Dict, other: Dict, names: Sequence[str], *,
                      amp_class: str, class_name: str, line_width: float) -> None:
    """The score of a match of two measurements and the difference of their
    curves. *names* - as the legend of the plot calls them; *amp_class* - what
    the score is weighed for, *class_name* - as the list of them calls it."""
    # the curves as the matching compares them: by grid bias alone
    # where the screen followed the anode
    points_a, points_b = curve_points(one), curve_points(other)
    name_a, name_b = names
    match = compute_matching(points_a, points_b, amp_class=amp_class)
    if match is None:
        apart = why_nothing_shared(one, other)
        QMessageBox.warning(
            parent, t('plot.Matching_delta'),
            t('msg.Not_enough_matching_data') + f"\n{name_a}: "
            + apart_text(apart.reason,
                         name_b if has_curves(one) else "",
                         own=apart.one, other=apart.other))
        return
    curves = compute_matching_curves(points_a, points_b)
    dialog, layout = _dialog(parent, t('msg.Matching_title', a=name_a, b=name_b))

    score = QLabel(t(
        'msg.Matching_score',
        pct=f"{match.match_pct:.1f}",
        delta=f"{100.0 - match.match_pct:.1f}",
        mean=f"{match.mean_delta:.2f}",
        max=f"{match.max_delta:.2f}",
        rms=f"{match.rms_delta:.2f}",
        n=str(match.n_points),
        cls=class_name,
    ))
    score.setToolTip(t('tip.Compare_match_amp_class'))
    score.setStyleSheet(STYLE_BOLD_LABEL)
    layout.addWidget(score)
    if match.doubt_pct >= DOUBT_TOLD_PCT:
        doubt = QLabel(warned(t('compare.match_Doubt', pct=f"{match.doubt_pct:.1f}")))
        doubt.setWordWrap(True)
        layout.addWidget(doubt)

    # which less which: above zero the first draws more
    run = grid_steps_of(one.get("data"))
    plot, colors = _delta_plot(t('plot.Delta_Ia_of', a=escape(name_a), b=escape(name_b)),
                               curves, DELTA_IN_MA, line_width, run)
    if colors:
        layout.addWidget(QLabel(f"{escape(t('plot.Delta_colors'))} &nbsp; " + _colors_told({
            color: f"{format_label('ug2_value', screen)} {t('common.V')}"
            for screen, color in colors.items()})))
    layout.addWidget(plot)
    share, _colors = _delta_plot(
        t('plot.Delta_Ia_share', ma=f"{DELTA_SHARE_FROM_MA:g}", pct=f"{DELTA_SHARE_STEP_PCT:g}"),
        curves, DELTA_IN_PERCENT, line_width, run)
    layout.addWidget(share)
    dialog.exec()


def _delta_plot(title: str, curves: Dict, mode: str, line_width: float,
                run: Optional[GridSteps]) -> Tuple[pg.PlotWidget, Dict]:
    """The difference of the curves in one of two units, and the colour of each
    level of the screen in it. ``run`` - what the grid was set to, if known."""
    plot = pg.PlotWidget()
    FittedTitle(plot).say(title)
    plot.showGrid(x=True, y=True, alpha=DEFAULT_GRID_ALPHA)
    return plot, PlotRenderer.render_matching_dialog(
        plot, curves, mode=mode, line_width=line_width, run=run)


# ── one lamp ──

def show_aging_trend(parent: QWidget, lamp: str, trend: List[AgingPoint]) -> None:
    """The current and the S of *lamp* from one measurement to the next."""
    dialog, layout = _dialog(parent, t('msg.Aging_title', lamp=lamp))
    colors = {connection: SERIES_PALETTE[turn % len(SERIES_PALETTE)] for turn, connection
              in enumerate(dict.fromkeys(map(_connection_of, trend)))}
    # what is missing is said: a scan that was not on the plot went unseen
    missing = []
    for values, title, unit, without in (
            ([point.ia_at_op for point in trend], t("compare.Ia_at_op"), t("plot.Ia_mA"),
             'compare.Aging_without_ia'),
            ([point.s for point in trend], t("compare.S_transconductance"), t("compare.S_mA_V"),
             'compare.Aging_without_srk')):
        if any(value is not None for value in values):
            layout.addWidget(_trend_plot(trend, values, title, unit, colors))
        if None in values:
            missing.append(t(without, count=values.count(None), total=len(values)))
    if not layout.count():
        missing.insert(0, t('msg.No_aging_data'))
    elif len(colors) > 1:
        # a connection is of one colour on both plots, which this line tells
        layout.insertWidget(0, QLabel(_colors_told({
            color: _connection_name(connection) for connection, color in colors.items()})))
    if missing:
        note = QLabel("\n".join(missing))
        note.setWordWrap(True)
        layout.addWidget(note)
    dialog.exec()


def _connection_of(point: AgingPoint) -> _Connection:
    offset = point.screen_offset_v
    return (point.mode, None if offset is None else round(offset / _ONE_OFFSET_V) * _ONE_OFFSET_V,
            point.section)


def _connection_name(connection: _Connection) -> str:
    mode, offset, section = connection
    name = t(LEGEND_MODE_KEYS[mode]) if mode in LEGEND_MODE_KEYS else NO_VALUE
    if offset is not None:
        name += PARTS_SEPARATOR + (
            f"Ug2 = Ua {offset:+.0f} {t('common.V')}".replace("-", MINUS_SIGN))
    if section is not None:
        name += PARTS_SEPARATOR + t("report.Section", an=section)
    return name


def _trend_plot(trend: List[AgingPoint], values: List[Optional[float]],
                title: str, unit: str, colors: Dict[_Connection, str]) -> pg.PlotWidget:
    """One quantity over the measurements of a lamp, a line for each
    connection it was measured in and each section of a double one: the S of
    a tube tied as a triode is no later S of the pentode - nor is that of a
    screen fifty volts below the anode, nor that of the other half -, and
    joined by one line it had "fallen"."""
    plot = pg.PlotWidget(title=title)
    plot.setLabel("left", unit)
    plot.setLabel("bottom", t("compare.Measurement"))
    plot.showGrid(x=True, y=True, alpha=DEFAULT_GRID_ALPHA)
    plot.getAxis("bottom").setTicks([[(i, str(i + 1)) for i in range(len(trend))]])
    # (the dates stand over the points, those at the edges too)
    plot.getPlotItem().getViewBox().setDefaultPadding(_ROOM_FOR_DATES)
    dates = [when_text(point.timestamp) for point in trend]
    # (of one day by the minute)
    of_a_day = len({date[:DAY_LENGTH] for date in dates}) < len(dates)
    middle = (min(v for v in values if v is not None)
              + max(v for v in values if v is not None)) / 2.0
    for connection, color in colors.items():
        at = [i for i, point in enumerate(trend)
              if values[i] is not None and _connection_of(point) == connection]
        if not at:
            continue
        plot.plot(at, [values[i] for i in at], pen=pg.mkPen(color, width=2),
                  symbol="o", symbolSize=8, symbolBrush=color)
        for i in at:
            label = pg.TextItem(dates[i] if of_a_day else dates[i][:DAY_LENGTH],
                                color=COLOR_MID_GRAY,
                                # (towards the middle: at the edge it is cut)
                                anchor=(0.5, 1.2 if values[i] <= middle else -0.2))
            label.setFont(trend_label_font())
            label.setPos(i, values[i])
            plot.addItem(label)
    return plot
