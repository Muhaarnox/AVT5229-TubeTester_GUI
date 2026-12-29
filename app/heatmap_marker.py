"""Heatmap marker with crosshair for pyqtgraph PlotWidgets.

Shows interpolated Z value from a 2D grid as the mouse moves over
an ImageItem heatmap. Displays crosshair lines, a dot marker, and
a tooltip with bilinear-interpolated values.

The pure ``interp_bilinear`` helper lives in :mod:`lm19.heatmap_interp`.

Usage:
    marker = HeatmapMarker(plot_widget, "Ia", "mA", ".2f")
    marker.set_grid(z_grid, x_vals, y_vals)
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF

from app.plot_tooltip import PointMark, place_under
from i18n_setup import t
from lm19.heatmap_interp import interp_bilinear

# A grid read beside the one of the map: the name of its quantity, its unit, the
# format of a figure, the grid, the voltages of its columns and of its rows.
AuxGrid = Tuple[str, str, str, np.ndarray, Sequence[float], Sequence[float]]


class HeatmapMarker:
    """Crosshair marker for 2D heatmap (ImageItem) plots.

    Tracks mouse position and shows bilinear-interpolated Z value
    from the underlying grid. No lock/cycle behaviour.

    Lifecycle:
    - Create once per plot widget.
    - plot.clear() is NOT called on heatmap plots, so reattach is not needed.
    - Call set_grid() after each render to update the data.
    """

    def __init__(self, plot_widget: pg.PlotWidget,
                 z_name: str = "Z", z_unit: str = "", z_fmt: str = ".2f") -> None:
        self._plot = plot_widget
        self._z_name = z_name
        self._z_unit = z_unit
        self._z_fmt = z_fmt

        self._z_grid: Optional[np.ndarray] = None
        self._x_vals: Optional[np.ndarray] = None
        self._y_vals: Optional[np.ndarray] = None
        self._aux: List[AuxGrid] = []
        self._measured: Optional[np.ndarray] = None
        self.mark = PointMark(plot_widget)

        # Mouse tracking
        self._proxy = pg.SignalProxy(
            plot_widget.scene().sigMouseMoved,
            rateLimit=60,
            slot=self._on_mouse_move,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_grid(self, z: np.ndarray, x_vals: Sequence[float], y_vals: Sequence[float]) -> None:
        """Set new grid data. x_vals = columns (Ua), y_vals = rows (Ug1)."""
        self._z_grid = np.asarray(z, dtype=float)
        self._x_vals = np.asarray(x_vals, dtype=float)
        self._y_vals = np.asarray(y_vals, dtype=float)
        self._measured = None
        self.mark.hide()

    def set_measured(self, measured: Optional[np.ndarray]) -> None:
        """Which cells of the grid were measured (the shape of the
        grid). Over a cell that was not — a curve read between two of
        its measured points — the tooltip says so. Given after
        :meth:`set_grid`, which forgets it."""
        self._measured = (None if measured is None
                          else np.asarray(measured, dtype=bool))

    def _cell(self, x: float, y: float) -> Tuple[int, int]:
        """Row and column of the cell around ``(x, y)``: the node
        nearest to it (a map draws a cell around each node)."""
        column = int(np.argmin(np.abs(self._x_vals - x)))
        row = int(np.argmin(np.abs(self._y_vals - y)))
        return row, column

    def cell_has_value(self, x: float, y: float) -> bool:
        """The cell around ``(x, y)`` carries a value. Over a cell that
        carries none the marker has nothing to read: the value of a
        neighbouring cell is not that of this one."""
        if self._z_grid is None:
            return False
        return not bool(np.isnan(self._z_grid[self._cell(x, y)]))

    def reads_between_points(self, x: float, y: float) -> bool:
        """The cell around ``(x, y)`` holds a value that was not
        measured there."""
        if self._measured is None or self._z_grid is None:
            return False
        return not bool(self._measured[self._cell(x, y)])

    def set_aux_grids(self, aux: Sequence[AuxGrid]) -> None:
        """Set auxiliary grids shown in tooltip below the main Z value: each
        is interpolated at the cursor position. Pass [] to clear."""
        self._aux = list(aux)

    def clear(self) -> None:
        """Remove grid data and hide marker."""
        self._z_grid = None
        self._x_vals = None
        self._y_vals = None
        self._aux = []
        self._measured = None
        self.mark.hide()

    # ------------------------------------------------------------------
    # Internal: mouse handling
    # ------------------------------------------------------------------

    def _on_mouse_move(self, evt: Sequence[QPointF]) -> None:
        if self._z_grid is None:
            return
        at = place_under(self._plot, evt[0])
        if at is not None:
            # Clamp to grid bounds so tooltip works at heatmap edges
            x = float(np.clip(at[0], self._x_vals[0], self._x_vals[-1]))
            y = float(np.clip(at[1], self._y_vals[0], self._y_vals[-1]))
            if self.cell_has_value(x, y):
                z = interp_bilinear(self._z_grid, self._x_vals, self._y_vals, x, y)
                if z is not None and not np.isnan(z):
                    self._show_at(x, y, z)
                    return
        self.mark.hide()

    # ------------------------------------------------------------------
    # Internal: display
    # ------------------------------------------------------------------

    def _show_at(self, x: float, y: float, z_val: float) -> None:
        """Mark the point (x, y) of the map and say what is read there."""
        lines = [f"{self._z_name}: {z_val:{self._z_fmt}} {self._z_unit}"]
        beside = [(aux, interp_bilinear(*aux[3:], x, y)) for aux in self._aux]
        read = [f"{name}: {value:{fmt}} {unit}" for (name, unit, fmt, *_grid), value in beside
                if value is not None and not np.isnan(value)]
        if read:
            lines.append(" &nbsp;×&nbsp; ".join(read))
        lines.append(f"Ua: {x:.1f} V &nbsp; Ug1: {y:.1f} V")
        if self.reads_between_points(x, y):
            lines.append(t('plot.Between_points'))
        self.mark.show_at(x, y, "<br>".join(lines))
