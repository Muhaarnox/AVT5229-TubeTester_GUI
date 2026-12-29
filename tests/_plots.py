"""The plots of the program without its window."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Iterable, List, NamedTuple, Optional, Tuple
from unittest.mock import MagicMock

if TYPE_CHECKING:
    import numpy as np
    from pyqtgraph import PlotWidget, TextItem

    from app.plot_manager import PlotManager
    from app.plotting import PlotRenderer
    from app.plotting.line_plot import LinePlot, SeriesShown
    from app.working_line import WorkingLineController


def checked(value: bool) -> MagicMock:
    """A box that stands ticked or not."""
    return MagicMock(**{"isChecked.return_value": value})


def holding(value: float) -> MagicMock:
    """A field that holds a number."""
    return MagicMock(**{"value.return_value": value})


def is_whole(plot: "PlotWidget") -> bool:
    """The view of a plot on the screen and its title stand inside its window,
    one under the other."""
    item, width = plot.getPlotItem(), plot.viewport().width()
    title = item.titleLabel.item.sceneBoundingRect()
    view = item.getViewBox().sceneBoundingRect()
    return (view.right() <= width + 1.0 and title.left() >= -1.0
            and title.right() <= width + 1.0 and title.bottom() <= view.top() + 1.0)


def line_renderer(**plots: Any) -> "PlotRenderer":
    """A renderer on the plots of lines: the 2-D one, the transfer curves
    and the curves of choice; ``plots`` -- others in their place."""
    import pyqtgraph as pg

    from app.plotting import PlotRenderer

    return PlotRenderer(**{
        "plot": pg.PlotWidget(), "contour_plot": pg.PlotWidget(),
        "contour_image": pg.ImageItem(), "transfer_plot": pg.PlotWidget(),
        "curves_plot": pg.PlotWidget(), **plots})


def full_renderer() -> "PlotRenderer":
    """A renderer on every plot of the window, the maps with their images."""
    import pyqtgraph as pg

    maps: Dict[str, Any] = {}
    for name in ("contour", "gm", "rp", "mu", "pa_map"):
        plot, image = pg.PlotWidget(), pg.ImageItem()
        plot.addItem(image)
        maps.update({f"{name}_plot": plot, f"{name}_image": image})
    return line_renderer(**maps)


def triode_renderer() -> "PlotRenderer":
    """... that is told by the measurement, series 0, that it is one of a triode:
    its points read no screen."""
    renderer = full_renderer()
    renderer.track_sids = {0}
    return renderer


def lines_of(renderer: "PlotRenderer", plot: "PlotWidget") -> "LinePlot":
    """What a renderer has drawn on one of its plots of lines."""
    (shown,) = [shown for shown in renderer.lines() if shown.widget is plot]
    return shown


class OneCurve(NamedTuple):
    """A curve as it was drawn: by itself, or between two gaps of a line."""

    x: "np.ndarray"
    y: "np.ndarray"
    opts: Dict[str, Any]                # of the line: its pen, its markers (their sizes: its own)


def curves_of(items: Iterable[Any]) -> List[OneCurve]:
    """The curves among these items of a plot, whichever lines they were put
    there with."""
    import numpy as np
    import pyqtgraph as pg

    found: List[OneCurve] = []
    for item in items:
        x, y = item.getOriginalDataset() if isinstance(item, pg.PlotDataItem) else (None, None)
        if x is None or not len(x):
            continue                    # (a sample of the legend)
        sizes = item.opts["symbolSize"]
        gaps = np.flatnonzero(np.isnan(x))
        for part in np.split(np.arange(len(x)), gaps):
            part = part[np.isfinite(x[part])]
            if len(part):
                own = [sizes[at] for at in part] if isinstance(sizes, list) else sizes
                found.append(OneCurve(x[part], y[part], {**item.opts, "symbolSize": own}))
    return found


def curves_on(plot: "PlotWidget") -> List[OneCurve]:
    return curves_of(plot.getPlotItem().listDataItems())


def names_in_the_legend(plot: "PlotWidget") -> List[str]:
    """... as they are read."""
    return [label.item.toPlainText() for _sample, label in plot.getPlotItem().legend.items]


def texts_on(plot: "PlotWidget") -> "List[TextItem]":
    """The texts on a plot - the labels of its curves, the name of a working
    line -, seen or not, in the order they were put there."""
    import pyqtgraph as pg
    return [item for item in plot.getPlotItem().items if isinstance(item, pg.TextItem)]


class AskedLabel(NamedTuple):
    """What a curve is to be called at its end, whether there is room for that or not:
    the item of a label is made when it first has a place."""

    text: str
    end: Tuple[float, float]
    color: str                      # "#rrggbb", what it is written in
    series_id: int
    level: Optional[float]          # the screen level and the anode voltage the
    ua: Optional[float]             # filters know its curve by
    names_level: bool               # it says that level, and is bold
    rank: float                     # who chooses a place first


def asked_labels(plot: "PlotWidget") -> List[AskedLabel]:
    """... of the curves in sight on a plot."""
    import pyqtgraph as pg

    from lm19.plot_style import label_ink
    return [AskedLabel(one.text, one.ask.end, label_ink(pg.mkColor(one.ask.color).name()), one.ask.series_id,
                       one.ask.ug2_key, one.ask.ua_key, one.names_level, one.rank)
            for one in plot.getPlotItem().curve_labels_layout.asked_for()]


def live_line(renderer: "PlotRenderer", engine: Any = None) -> "WorkingLineController":
    """The live line over the 2-D plot of a renderer, with no panel."""
    from app.working_line import WorkingLineController
    from lm19.amp_engine import AmpParams

    return WorkingLineController(plot=renderer.plot, engine=engine or MagicMock(),
                                 get_params=AmpParams, renderer=renderer)


def draw_families(renderer: "PlotRenderer", points: List[Dict], series: "SeriesShown", *, transfer: bool,
                  quantity: str = "Ia", along: str = "Ua", **more: Any) -> "PlotWidget":
    """Draw on the Transfer plot, or a quantity along a voltage on the Curves
    plot; that plot."""
    if transfer:
        renderer.render_transfer(points, series, **more)
        return renderer.transfer_plot
    renderer.render_curves(points, quantity, along, series, **more)
    return renderer.curves_plot


class Drawings:
    """The drawings of the plots of lines from now on: the 2D one, Transfer,
    Curves. They are watched, and go on."""

    def __init__(self, renderer: "PlotRenderer") -> None:
        self.each: List[MagicMock] = []
        for name in ("render_plot_2d", "render_transfer", "render_curves"):
            watched = MagicMock(wraps=getattr(renderer, name))
            setattr(renderer, name, watched)
            self.each.append(watched)

    def counts(self) -> List[int]:
        return [drawing.call_count for drawing in self.each]

    def series(self) -> "List[SeriesShown]":
        """What each that was drawn was last told of the series."""
        return [series_of(drawing) for drawing in self.each if drawing.called]


def series_of(drawing: MagicMock) -> "SeriesShown":
    """What the last call of a drawing was told of the series."""
    from app.plotting.line_plot import SeriesShown

    called = drawing.call_args
    return next(given for given in (*called.args, *called.kwargs.values()) if isinstance(given, SeriesShown))


def show_the_sweep(plot: "Any", result: "Any") -> None:
    """Draw an analysis on a sweep plot of the amplifier tab, its figures held
    to the limits of its own settings."""
    plot.draw(result, lambda _source: result.params)


def plot_manager(widgets: Optional[Dict[str, Any]] = None, renderer: Any = None,
                 **state: Any) -> "PlotManager":
    """The manager of the plots on a renderer that only listens; ``state``
    -- what it holds from the start (``points``, ``series_labels`` ...)."""
    from app.plot_manager import PlotManager

    manager = PlotManager(renderer or MagicMock(), {} if widgets is None else widgets)
    for name, value in state.items():
        if not hasattr(manager, name):
            raise AttributeError(f"a plot manager has no {name!r}")
        setattr(manager, name, value)
    return manager
