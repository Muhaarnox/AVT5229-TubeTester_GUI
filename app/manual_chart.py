"""The anode and the screen current of the Manual tab as they go, over the last
minute."""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import partial
from typing import Callable, List, Optional, Union

import pyqtgraph as pg
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QCheckBox, QColorDialog, QGridLayout, QGroupBox, QPushButton

from app.ui_theme import COLOR_IA, COLOR_IG2, swatch_stylesheet
from app.widget_factory import make_int_spinbox
from i18n_setup import t
from lm19.plot_style import DEFAULT_GRID_ALPHA

# ── module local constants ──
# How far above its largest value the scale of each line of the chart goes. The
# two are not alike: of a tube that stands still both lines are straight, and
# with one headroom they lay on each other, the screen current under the anode's.
_IA_HEADROOM = 1.1
_IG2_HEADROOM = 1.5
_LEAST_SCALE_MA = 0.1
_HISTORY_S = 60.0
_LINE_WIDTH = 2
_SWATCH_PX = 24
_LEGEND_OFFSET = (60, 10)


@dataclass(frozen=True)
class _Words:
    """What is said of a line, by the keys of the texts."""
    name: str
    axis: str
    tip_visible: str
    tip_color: str
    tip_width: str


_OF_IA = _Words('common.Ia', 'plot.Ia_mA', 'tip.Ia_line_visible', 'tip.Ia_line_color', 'tip.Ia_line_width')
_OF_IG2 = _Words('common.Ig2', 'plot.Ig2_mA', 'tip.Ig2_line_visible', 'tip.Ig2_line_color', 'tip.Ig2_line_width')


class _Line:
    """One of the two currents: a curve on a scale of its own, and the controls
    it is drawn by."""

    def __init__(self, words: _Words, curve: Union[pg.PlotDataItem, pg.PlotCurveItem], color: str,
                 scale: Union[pg.PlotWidget, pg.ViewBox], headroom: float,
                 axis: pg.AxisItem, label_the_axis: Callable[..., None]) -> None:
        self.data: List[float] = []
        self.curve = curve
        self._words = words
        self._color = QColor(color)
        self._scale = scale
        self._headroom = headroom
        self._axis = axis
        self._label_the_axis = label_the_axis
        self.visible_cb = QCheckBox(t('common.Label_colon', label=t(words.name)))
        self.visible_cb.setChecked(True)
        self.visible_cb.setToolTip(t(words.tip_visible))
        self.visible_cb.toggled.connect(self._show)
        self.color_btn = QPushButton()
        self.color_btn.setFixedSize(_SWATCH_PX, _SWATCH_PX)
        self.color_btn.setStyleSheet(swatch_stylesheet(self._color.name()))
        self.color_btn.setToolTip(t(words.tip_color))
        self.color_btn.clicked.connect(self._pick_a_color)
        self.width_spin = make_int_spinbox(
            min_val=1, max_val=6, value=_LINE_WIDTH,
            tooltip_key=words.tip_width,
            on_change=lambda _width: self._draw_anew(),
        )

    def _show(self, visible: bool) -> None:
        """The curve and its axis."""
        self.curve.setVisible(visible)
        self._axis.setVisible(visible)

    def _pick_a_color(self) -> None:
        color = QColorDialog.getColor(self._color, self.color_btn,
                                      t('msg.Choose_color', name=t(self._words.name).upper()))
        if color.isValid():
            self._color = color
            self.color_btn.setStyleSheet(swatch_stylesheet(color.name()))
            self._draw_anew()

    def _draw_anew(self) -> None:
        self.curve.setPen(pg.mkPen(self._color.name(), width=self.width_spin.value()))
        self._label_the_axis(t(self._words.axis), color=self._color.name())
        self._show(self.visible_cb.isChecked())     # (an axis given a label comes into sight)

    def follow_the_data(self, follows: bool) -> None:
        """Whether the scale is that of the curve alone, wherever it stands."""
        self._scale.enableAutoRange(axis="y", enable=follows)

    def scale_from_zero(self) -> None:
        self._scale.setYRange(0, max(max(self.data, default=0.0) * self._headroom, _LEAST_SCALE_MA), padding=0)


class CurrentsChart:
    """The plot, and the box of its controls."""

    def __init__(self) -> None:
        self.times: List[float] = []
        self._began_s: Optional[float] = None
        self._build_the_plot()
        self.controls = self._build_the_controls()

    def _build_the_plot(self) -> None:
        self.plot = pg.PlotWidget(title=t('plot.Ia_Ig2_realtime'))
        self.plot.setLabel("left", t('plot.Ia_mA'), color=COLOR_IA)
        self.plot.setLabel("bottom", t('plot.Time_s'))
        self.plot.showGrid(x=True, y=True, alpha=DEFAULT_GRID_ALPHA)
        ia_curve = self.plot.plot([], [], pen=pg.mkPen(COLOR_IA, width=_LINE_WIDTH), name=t("common.Ia"))

        # Second Y axis for Ig2
        self._ig2_view = pg.ViewBox()
        self.plot.scene().addItem(self._ig2_view)
        ig2_axis = self.plot.getAxis("right")
        ig2_axis.linkToView(self._ig2_view)
        self._ig2_view.setXLink(self.plot)
        self.plot.showAxis("right")
        ig2_axis.setLabel(t('plot.Ig2_mA'), color=COLOR_IG2)
        ig2_curve = pg.PlotCurveItem(pen=pg.mkPen(COLOR_IG2, width=_LINE_WIDTH))
        self._ig2_view.addItem(ig2_curve)
        # Keep Ig2 view synced on resize
        self.plot.getViewBox().sigResized.connect(self._sync_the_ig2_view)
        legend = self.plot.addLegend(offset=_LEGEND_OFFSET)
        legend.addItem(ia_curve, t('common.Ia'))
        legend.addItem(ig2_curve, t('common.Ig2'))

        self.ia = _Line(_OF_IA, ia_curve, COLOR_IA, self.plot, _IA_HEADROOM,
                        self.plot.getAxis("left"), partial(self.plot.setLabel, "left"))
        self.ig2 = _Line(_OF_IG2, ig2_curve, COLOR_IG2, self._ig2_view, _IG2_HEADROOM,
                         ig2_axis, ig2_axis.setLabel)
        # (the scales begin at zero to start with)
        for line in (self.ia, self.ig2):
            line.follow_the_data(False)

    def _build_the_controls(self) -> QGroupBox:
        box = QGroupBox(t('manual.Chart_Controls'))
        grid = QGridLayout(box)
        grid.setContentsMargins(6, 6, 6, 6)
        grid.setHorizontalSpacing(6)
        self.from_zero_cb = QCheckBox(t('manual.Y_from_0'))
        self.from_zero_cb.setChecked(True)
        self.from_zero_cb.setToolTip(t('tip.Y_from_0'))
        self.from_zero_cb.toggled.connect(self._on_from_zero_toggled)
        self.reset_btn = QPushButton(t('manual.Reset_Chart'))
        self.reset_btn.setToolTip(t("tip.Manual_reset_chart"))
        self.reset_btn.clicked.connect(self.reset)
        widgets = (self.ia.visible_cb, self.ia.color_btn, self.ia.width_spin,
                   self.ig2.visible_cb, self.ig2.color_btn, self.ig2.width_spin,
                   self.from_zero_cb, self.reset_btn)
        for column, widget in enumerate(widgets):
            grid.addWidget(widget, 0, column)
        grid.setColumnStretch(len(widgets), 1)
        return box

    def _on_from_zero_toggled(self, from_zero: bool) -> None:
        """When on, Y axes auto-scale but start from 0."""
        for line in (self.ia, self.ig2):
            line.follow_the_data(not from_zero)
        if from_zero:
            self._scale_from_zero()

    def _scale_from_zero(self) -> None:
        if self.times:
            self.ia.scale_from_zero()
            self.ig2.scale_from_zero()

    def _sync_the_ig2_view(self) -> None:
        """Keep Ig2 ViewBox geometry in sync with main plot."""
        self._ig2_view.setGeometry(self.plot.getViewBox().sceneBoundingRect())

    def reset(self) -> None:
        self._began_s = None
        self.times, self.ia.data, self.ig2.data = [], [], []
        for line in (self.ia, self.ig2):
            line.curve.setData([], [])

    def add(self, ia: float, ig2: float) -> None:
        """One more reading of the two, taken now."""
        if self._began_s is None:
            self._began_s = time.monotonic()
        elapsed = time.monotonic() - self._began_s
        self.times.append(elapsed)
        self.ia.data.append(ia)
        self.ig2.data.append(ig2)
        gone = next(at for at, taken in enumerate(self.times) if elapsed - taken <= _HISTORY_S)
        for series in (self.times, self.ia.data, self.ig2.data):
            del series[:gone]
        for line in (self.ia, self.ig2):
            line.curve.setData(self.times, line.data)
        if self.from_zero_cb.isChecked():
            self._scale_from_zero()
