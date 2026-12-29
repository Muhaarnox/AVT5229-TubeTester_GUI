"""Bilinear interpolation for heatmap grids — pure logic, no Qt.

The interactive ``HeatmapMarker`` widget that consumes this function
lives in ``app/heatmap_marker.py``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


# A cell of no width at all is taken for one this wide.
_LEAST_CELL = 1e-12


def _beside_itself(axis: np.ndarray) -> np.ndarray:
    """The axis of a lone row (column) laid beside itself: the values between
    the two are the ones it has."""
    return np.array([axis[0], axis[0] + 1.0])


def interp_bilinear(z_grid: np.ndarray, x_vals: np.ndarray,
                    y_vals: np.ndarray, mx: float, my: float
                    ) -> Optional[float]:
    """Bilinear interpolation on a 2D grid.

    Args:
        z_grid: 2D array, shape (len(y_vals), len(x_vals)).
                z_grid[row, col] where row corresponds to y_vals,
                col corresponds to x_vals.
        x_vals: sorted 1D array of X-axis values (columns).
        y_vals: sorted 1D array of Y-axis values (rows).
        mx: query X coordinate.
        my: query Y coordinate.

    Returns:
        Interpolated value, or None if out of range or insufficient data.
        A map of one row (or column) is read along it: the Gm map of a scan
        with two grid levels is one row of cells between them.
    """
    if x_vals is None or y_vals is None or z_grid is None:
        return None
    if z_grid.size == 0 or z_grid.shape != (len(y_vals), len(x_vals)):
        return None
    if len(y_vals) == 1:
        z_grid, y_vals = np.repeat(z_grid, 2, axis=0), _beside_itself(y_vals)
    if len(x_vals) == 1:
        z_grid, x_vals = np.repeat(z_grid, 2, axis=1), _beside_itself(x_vals)
    nx, ny = len(x_vals), len(y_vals)

    # Check bounds
    if mx < x_vals[0] or mx > x_vals[-1]:
        return None
    if my < y_vals[0] or my > y_vals[-1]:
        return None

    # Find cell indices
    # ix: index such that x_vals[ix] <= mx <= x_vals[ix+1]
    ix = int(np.searchsorted(x_vals, mx, side='right')) - 1
    iy = int(np.searchsorted(y_vals, my, side='right')) - 1

    # Clamp to valid range (handle mx == x_vals[-1] edge)
    ix = min(ix, nx - 2)
    iy = min(iy, ny - 2)

    x0, x1 = x_vals[ix], x_vals[ix + 1]
    y0, y1 = y_vals[iy], y_vals[iy + 1]

    # Four corner values
    q00 = z_grid[iy, ix]
    q10 = z_grid[iy, ix + 1]
    q01 = z_grid[iy + 1, ix]
    q11 = z_grid[iy + 1, ix + 1]

    corners = np.array([q00, q10, q01, q11])
    if np.any(np.isnan(corners)):
        # beside a cell that was not measured: the nearest corner that was
        dx = (mx - x0) / max(x1 - x0, _LEAST_CELL)
        dy = (my - y0) / max(y1 - y0, _LEAST_CELL)
        away = np.array([dx ** 2 + dy ** 2, (1 - dx) ** 2 + dy ** 2,
                         dx ** 2 + (1 - dy) ** 2, (1 - dx) ** 2 + (1 - dy) ** 2])
        nearest = int(np.argmin(np.where(np.isnan(corners), np.inf, away)))
        return None if np.isnan(corners[nearest]) else float(corners[nearest])

    # Bilinear interpolation
    dx = (mx - x0) / (x1 - x0)
    dy = (my - y0) / (y1 - y0)

    val = (q00 * (1 - dx) * (1 - dy) +
           q10 * dx * (1 - dy) +
           q01 * (1 - dx) * dy +
           q11 * dx * dy)

    return float(val)
