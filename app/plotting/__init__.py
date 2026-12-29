"""Plotting package — Qt-dependent plot rendering primitives.

Submodules:
  - renderer: ``PlotRenderer``, all the plots of the measured data
  - line_plot: ``LinePlot``, one plot of lines with what stands beside its
    curves; line_style, line_filters — what the three of them share
  - groups_2d, plot_2d: the curves of the 2D plot and their drawing
  - curve_families: the drawing of the Transfer and Curves plots
  - heat_map: ``HeatMap``, one map; the grids the maps show
  - overlays: what is drawn over them (zone, limits, load line, model)
  - screen_power: the readings and the region over the limit of the screen
  - curve_labels, legend, fitted_title, point_notes: the captions
  - delta_plot: the differences between the tubes of a match

What they draw is computed without Qt: ``lm19.plotting.grids``,
``lm19.curve_data``.
"""

from app.plotting.renderer import PlotRenderer

__all__ = ["PlotRenderer"]
