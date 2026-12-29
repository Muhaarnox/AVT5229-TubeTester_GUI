"""Snap-to-curve marker with crosshair for pyqtgraph PlotWidgets.

Provides a visual marker (dot) that snaps to the nearest curve on the plot,
crosshair lines, and a tooltip showing interpolated values. The marker
slides along curves as the mouse moves horizontally; a click switches
curves.

Pure data structures (CurveData, FIELDS_*, build_compare_curves, …) live
in :mod:`lm19.curve_data`.

Usage:
    marker = CurveMarker(plot_widget, fields=FIELDS_2D)
    marker.set_curves(curves)  # list of CurveData
    # marker auto-tracks mouse; call marker.clear() before re-render
"""

from __future__ import annotations

import math
from html import escape
from typing import Dict, List, Optional, Sequence

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, Qt
from pyqtgraph.GraphicsScene.mouseEvents import MouseClickEvent

from app.plot_tooltip import PointMark, place_under
from i18n_setup import t
from lm19.constants import EPS, MW_PER_W
from lm19.curve_data import CURVE_IG2, CURVE_UG2, FIELDS_2D, CurveData
from lm19.label_formats import format_label


class CurveMarker:
    """Snap-to-curve marker with crosshair and tooltip.

    Features:
    - Crosshair (dashed h+v lines) follows interpolated position
    - Bright dot marker snaps to nearest curve
    - Tooltip shows interpolated values
    - Free mode: mouse auto-snaps to nearest curve
    - Click: lock to current curve (marker slides along it, won't jump)
    - Click again: unlock (back to auto-snap)

    Lifecycle:
    - Create once per plot widget.
    - After plot.clear() call reattach() to re-add visual items.
    - Signal connections are made once and survive plot.clear().
    """

    def __init__(self, plot_widget: pg.PlotWidget, fields: Optional[Dict] = None,
                 lock_px: int = 15) -> None:
        self._plot = plot_widget
        self._fields = fields or FIELDS_2D
        self._lock_px = lock_px  # click-to-lock proximity in pixels
        self._curves: List[CurveData] = []
        self._current_curve_idx: int = -1
        self._locked: bool = False
        # (made once: it survives reattach)
        self.mark = PointMark(plot_widget)

        # --- Connect signals once ---
        self._proxy = pg.SignalProxy(
            plot_widget.scene().sigMouseMoved,
            rateLimit=60,
            slot=self._on_mouse_move,
        )
        plot_widget.scene().sigMouseClicked.connect(self._on_mouse_click)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reattach(self) -> None:
        """Re-add visual items after plot.clear() removed them.

        Call this instead of creating a new CurveMarker to avoid
        accumulating signal connections.
        """
        self.mark.attach()
        self.clear()

    def set_curves(self, curves: List[CurveData]) -> None:
        """Set new curve data. Resets current curve selection."""
        self._curves = curves
        self._current_curve_idx = -1
        self._locked = False
        self.mark.hide()

    def clear(self) -> None:
        """Remove all curves and hide marker."""
        self.set_curves([])

    def set_fields(self, fields: Dict) -> None:
        """Change tooltip field configuration."""
        self._fields = fields

    # ------------------------------------------------------------------
    # Internal: mouse handling
    # ------------------------------------------------------------------

    def _on_mouse_move(self, evt: Sequence[QPointF]) -> None:
        """Track mouse: locked → slide along curve, free → snap to nearest."""
        if not self._curves:
            return
        at = place_under(self._plot, evt[0])
        if at is None:
            if not self._locked:
                self.mark.hide()
            return
        x, y = at
        if self._locked and self._current_curve_idx >= 0:
            # Locked: slide along the locked curve; outside its X range the
            # mark keeps its last position
            self._show_on(self._current_curve_idx, x)
            return
        # Free: snap to nearest curve
        nearest = self._find_nearest_curve(x, y)
        if nearest >= 0:
            self._current_curve_idx = nearest
        if nearest < 0 or not self._show_on(nearest, x):
            self.mark.hide()

    def _on_mouse_click(self, evt: MouseClickEvent) -> None:
        """Left click: lock to curve / cycle through overlapping curves.

        Lock only activates when the click is close to the nearest curve
        (within _lock_px pixels).
        """
        if not self._curves or evt.button() != Qt.MouseButton.LeftButton:
            return
        at = place_under(self._plot, evt.scenePos())
        if at is None:
            return
        x, y = at
        current = self._current_curve_idx
        if self._locked:
            # Near the locked curve → the next one at this X; away from it, or
            # with no other curve there → unlock
            following = (self._find_next_curve(x, y, current)
                         if self._is_near_curve(x, y, current) else -1)
            if following in (-1, current):
                self._locked = False
            else:
                self._current_curve_idx = following
                self._show_on(following, x)
        elif self.mark.visible and current >= 0:
            # Free → lock only if click is close to the current curve
            if self._is_near_curve(x, y, current):
                self._locked = True

    # ------------------------------------------------------------------
    # Internal: curve math
    # ------------------------------------------------------------------

    def _is_near_curve(self, mx: float, my: float, curve_idx: int) -> bool:
        """Check if (mx, my) is close to the curve (within _lock_px pixels)."""
        curve = self._curves[curve_idx]
        yi = self._interp_y(curve, mx)
        if yi is None:
            return False
        # Convert data Y-distance to pixel distance
        vb = self._plot.getPlotItem().vb
        p1 = vb.mapViewToScene(QPointF(mx, my))
        p2 = vb.mapViewToScene(QPointF(mx, yi))
        dy_px = abs(p1.y() - p2.y())
        return dy_px < self._lock_px

    @staticmethod
    def _interp_y(curve: CurveData, x_val: float) -> Optional[float]:
        """Interpolate Y value on curve at given X. Returns None if out of range
        and in a gap of the curve."""
        xarr = curve.x
        yarr = curve.y
        if len(xarr) < 2:
            return None
        if x_val < xarr[0] or x_val > xarr[-1]:
            return None
        value = float(np.interp(x_val, xarr, yarr))
        return value if math.isfinite(value) else None

    def _find_nearest_curve(self, mx: float, my: float) -> int:
        """Find curve index nearest to (mx, my) by normalized 2D distance."""
        vr = self._plot.getPlotItem().vb.viewRange()
        x_range = max(vr[0][1] - vr[0][0], EPS)
        y_range = max(vr[1][1] - vr[1][0], EPS)

        best_idx = -1
        best_dist = float('inf')

        for idx, curve in enumerate(self._curves):
            yi = self._interp_y(curve, mx)
            if yi is not None:
                dy = (yi - my) / y_range
                dist = dy * dy
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
            else:
                # Try nearest point on curve
                if len(curve.x) == 0:
                    continue
                dists = ((curve.x - mx) / x_range) ** 2 + ((curve.y - my) / y_range) ** 2
                min_d = float(np.min(dists, initial=math.inf, where=np.isfinite(dists)))
                if min_d < best_dist:
                    best_dist = min_d
                    best_idx = idx

        return best_idx

    def _find_next_curve(self, mx: float, my: float, current_idx: int) -> int:
        """Find the next curve at mx, cycling through by Y distance.

        Returns the curve after current_idx in the Y-distance-sorted list.
        Wraps around to the nearest if at end of list.
        """
        # Build list of (distance, idx) for all curves covering mx
        candidates = []
        for idx, curve in enumerate(self._curves):
            yi = self._interp_y(curve, mx)
            if yi is not None:
                candidates.append((abs(yi - my), idx))
        if not candidates:
            return -1
        # Sort by distance
        candidates.sort(key=lambda t: t[0])
        # Find current_idx position in sorted list
        indices = [c[1] for c in candidates]
        try:
            pos = indices.index(current_idx)
            # Advance to next; wrap around
            next_pos = (pos + 1) % len(indices)
            return indices[next_pos]
        except ValueError:
            return indices[0]

    # ------------------------------------------------------------------
    # Internal: display
    # ------------------------------------------------------------------

    def _show_on(self, curve_idx: int, x: float) -> bool:
        """Mark the point of a curve at *x*; False — it has none there."""
        curve = self._curves[curve_idx]
        y = self._interp_y(curve, x)
        if y is None:
            return False
        self._show_at(x, y, curve)
        return True

    def _show_at(self, x: float, y: float, curve: CurveData) -> None:
        """Mark the point (x, y) of a curve and say what is read there."""
        self.mark.show_at(x, y, "<br>".join(self._said_of(x, y, curve)))

    def _said_of(self, x: float, y: float, curve: CurveData) -> List[str]:
        """The lines of the hint: the source of the curve, the two quantities of
        the axes, those the curve carries along, the powers."""
        f = self._fields
        lines = [f"<b>{escape(curve.label)}</b>"] if curve.label else []
        lines.append(f"{f['y_name']}: {y:{f['y_fmt']}} {f['y_unit']} &nbsp; "
                     f"{f['x_name']}: {x:{f['x_fmt']}} {f['x_unit']}")
        carried = [(ef, self._carried(curve, ef["key"], x)) for ef in f.get("extra", [])]
        extra = [f"{ef['name']}: {ef['fmt'](value) if callable(ef['fmt']) else format(value, ef['fmt'])} {ef['unit']}"
                 for ef, value in carried if value is not None]
        if extra:
            lines.append(" &nbsp; ".join(extra))
        if f.get("show_pa"):
            lines.append(self._powers(x, y, curve))
        if self._locked:
            lines.append(f"<i>{t('plot.Marker_held')}</i>")
        return lines

    def _carried(self, curve: CurveData, key: str, x: float) -> Optional[float]:
        """A quantity the curve carries along, read at *x*."""
        values = curve.extra.get(key)
        if values is None or len(values) != len(curve.x):
            return None
        return self._interp_y(CurveData(x=curve.x, y=values), x)

    def _powers(self, ua: float, ia: float, curve: CurveData) -> str:
        """The anode power (for 2D/Compare, where x=Ua, y=Ia) and, with the
        screen of the curve known, that of the screen."""
        said = format_label("pa", ua * ia / MW_PER_W)
        ug2, ig2 = (self._carried(curve, key, ua) for key in (CURVE_UG2, CURVE_IG2))
        if ug2 is not None and ig2 is not None and ug2 > 0:
            said += " &nbsp; " + format_label("pg2", ug2 * ig2 / MW_PER_W)
        return said
