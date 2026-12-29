"""The "HD/Pout vs Ra" dialog: the load of the stage on the amplifier panel swept
over the measured curves."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QLabel, QMessageBox, QVBoxLayout, QWidget

from app.amplifier_report import method_label
from app.plot_axes import numbers_in_the_unit_of_the_label
from app.stage_text import (
    circuit_name,
    hd2_alone_mark,
    left_out_reason,
    left_out_reasons,
    load_name,
    sweep_edge_mark,
)
from app.ui_theme import (
    COLOR_ACCENT_BLUE,
    COLOR_LEVEL_BAD,
    COLOR_LEVEL_GOOD,
    COLOR_LEVEL_WARN,
    SERIES_PALETTE,
    STYLE_BOLD_LABEL,
)
from i18n_setup import t
from lm19 import amplifier
from lm19.amp_figures import resolve_hd_method
from lm19.amp_pair import points_of_tube_b
from lm19.amplifier.constants import (
    CIRCUIT_CF, CIRCUIT_PP, CIRCUIT_SE_XFMR, DIST_ERR_UNKNOWN, HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV,
)
from lm19.analysis import select_analysis_points
from lm19.constants import SOURCE_MEASUREMENTS
from lm19.label_formats import PARTS_SEPARATOR, format_label, significant
from lm19.plot_style import DEFAULT_GRID_ALPHA

if TYPE_CHECKING:
    from lm19.amp_engine import AmpParams
    from lm19.app_config import AppConfig
    from lm19.plotting.grids import GridSteps

log = logging.getLogger(__name__)

# ── module local constants ──
# How far the load is swept where no configuration says: up to so many times
# the load of the panel, to this at least, from this on, kilohms; in so many
# steps.
RA_SWEEP_FACTOR_DEFAULT = 4.0
RA_SWEEP_MAX_ABS_DEFAULT = 20.0
RA_SWEEP_MIN_ABS_DEFAULT = 0.5
RA_SWEEP_STEPS_DEFAULT = 80
_DIALOG_SIZE_PX = (700, 500)
_CURVE_WIDTH = 2


@dataclass(frozen=True)
class _Range:
    """The loads to sweep, kilohms."""

    least: float
    most: float
    steps: int

    @classmethod
    def around(cls, load: float, config: Optional["AppConfig"]) -> "_Range":
        """Those the dialog shows for a stage with this load."""
        if config is None:
            return cls(RA_SWEEP_MIN_ABS_DEFAULT,
                       max(load * RA_SWEEP_FACTOR_DEFAULT, RA_SWEEP_MAX_ABS_DEFAULT),
                       RA_SWEEP_STEPS_DEFAULT)
        return cls(config.ra_dialog_min_abs_kohm,
                   max(load * config.ra_dialog_max_factor, config.ra_dialog_max_abs_kohm),
                   config.ra_dialog_steps)

    def inside(self, loads: Sequence[float]) -> List[float]:
        return [load for load in loads if self.least <= load <= self.most]


@dataclass
class _Sweep:
    """The stage of the panel over its loads: ``points`` — of the series it is
    analysed on, ``points_b`` — of the second tube of a pair of two, ``load`` —
    the one of the panel, ``half_swing`` — as set there (``None`` — left on
    auto). What came of it: ``rows``, a load each, and why loads were
    ``left_out``; ``read_by`` — the method they are read by."""

    params: "AmpParams"
    points: List[Dict]
    points_b: Optional[List[Dict]]
    load: float
    half_swing: Optional[float]
    rows: List[Dict] = field(default_factory=list)
    left_out: List[str] = field(default_factory=list)
    read_by: str = HD_METHOD_5POINT

    @classmethod
    def of(cls, points: List[Dict], params: "AmpParams") -> "_Sweep":
        load = {CIRCUIT_PP: params.pp_raa, CIRCUIT_CF: params.cf_rl}.get(params.circuit, params.ra)
        # the series the panel analyses, as the engine takes them — not
        # every series on the plot: the curves of one Ug1 of two tubes,
        # gathered by their grid voltage, are no curve
        return cls(params, select_analysis_points(points, series_id=params.series_id),
                   points_of_tube_b(points, params), load,
                   params.half_swing if params.half_swing and params.half_swing > 0 else None)

    def run(self, loads: _Range, plot_loads: Sequence[float]) -> None:
        """Compute it: a pair sweeps Ra_aa via the PP path, a stage with a
        transformer — the transformer sweep, a cathode follower — its external
        load at the cathode resistor it has. (With the swing left on auto it is
        the one read at the load of the panel — one swing for every load.)"""
        params, points = self.params, self.points
        common = {"ug1_bias": params.ug1_bias, "half_swing": self.half_swing,
                  "ug2_filter": params.ug2_filter, "steps": loads.steps,
                  "left_out": self.left_out, "swing_at": self.load}
        if params.circuit == CIRCUIT_PP:
            # (by the method the panel reads its curves by, and as there by five
            # ordinates where that one gives nothing: they know no fifth harmonic,
            # and the least THD of a pair was where the third one passes zero)
            method = resolve_hd_method(params.hd_method, SOURCE_MEASUREMENTS)
            for self.read_by in dict.fromkeys((
                    method if method == HD_METHOD_CHEBYSHEV else HD_METHOD_5POINT, HD_METHOD_5POINT)):
                self.left_out.clear()
                self.rows = amplifier.sweep_ra_pp(
                    points, params.ub, loads.least, loads.most, points_b=self.points_b,
                    ra_dc=params.pp_ra_dc, hd_method=self.read_by, **common)
                if self.rows:
                    break
        elif params.circuit == CIRCUIT_CF:
            self.rows = amplifier.sweep_follower_load(
                points, params.ub, params.cf_rk, loads.least, loads.most,
                include=loads.inside([self.load]), **common)
        else:
            self.rows = amplifier.sweep_ra(
                points, params.ub, loads.least, loads.most,
                transformer=params.circuit == CIRCUIT_SE_XFMR, ra_dc=params.ra_dc,
                include=loads.inside(plot_loads), **common)

    def method(self) -> str:
        """How the figures are read, for the title: what of the stage the sweep
        does not see has to be said there."""
        params = self.params
        said = [method_label(self.read_by)]
        if params.circuit == CIRCUIT_CF:
            said.append(t("plot.Ra_sweep_at_rk", rk=format_label("ra_value", params.cf_rk)))
        if (params.circuit in amplifier.TRANSFORMER_CIRCUITS
                and (params.ul_tap or params.cathode_winding)):
            # the sweep runs on the measured curves and does not see the
            # windings of the stage
            said.append(t('plot.Wl_no_windings'))
        if params.screen_resistor:
            # nor the resistor in series with the screen
            said.append(t('plot.Wl_no_screen_resistor'))
        # the swing its rows were read at — on the measured curves, which
        # need not be the swing the panel reads on a model
        said.append(t("plot.Ra_sweep_swing", swing=f"{self.rows[0]['half_swing']:.2f}"))
        return PARTS_SEPARATOR.join(said)


def show_ra_sweep(parent: Optional[QWidget], points: List[Dict], params: Optional["AmpParams"],
                  config: Optional["AppConfig"] = None,
                  plot_loads: Sequence[float] = (), run: Optional["GridSteps"] = None) -> None:
    """Sweep the load of the stage of the panel (``params``) over the measured
    ``points`` and show it. The circuit and the method go into the title,
    the load is named as the circuit names it: a sweep of one stage read
    as that of another.
    ``plot_loads`` — the loads of the load plot of the tab, the load
    of the panel among them: those inside its range are swept too, so
    on the curve of the tab its least is not behind the mark (its own
    grid read 3.4 kΩ beside a mark at 4.0). ``run`` — what the scan of the tube
    set the grid to, where it is known: its levels are called so."""
    if not points:
        QMessageBox.warning(parent, t('plot.Ra_sweep'), t('msg.No_data_for_Ra_sweep'))
        return
    if params is None:
        log.warning("show_ra_sweep called without amp params — "
                    "dialog skipped (programming error at call site)")
        return
    sweep = _Sweep.of(points, params)
    sweep.run(_Range.around(sweep.load, config), plot_loads)
    if not sweep.rows:
        # the dialog sweeps the measured curves whatever the source of
        # the panel: a refusal that does not say so reads as one of
        # the stage the panel computes
        QMessageBox.warning(parent, t('plot.Ra_sweep'), t(
            'msg.Ra_sweep_empty_on_curves',
            method=method_label(sweep.read_by),
            reason=why_no_ra_sweep(
                params, sweep.points, sweep.points_b, sweep.half_swing, sweep.left_out, run)))
        return
    _dialog(parent, sweep).exec()


def _dialog(parent: Optional[QWidget], sweep: _Sweep) -> QDialog:
    params, load = sweep.params, load_name(sweep.params.circuit, t)
    dlg = QDialog(parent)
    dlg.setWindowTitle(
        t('msg.Ra_sweep_title', load=load, ub=format_label("ua_value", params.ub))
        + f" — {circuit_name(params.circuit, t)}{PARTS_SEPARATOR}{sweep.method()}")
    dlg.resize(*_DIALOG_SIZE_PX)
    layout = QVBoxLayout(dlg)
    layout.addWidget(_extremes(sweep, load))
    # the points left out are no rows: the plot is missing them, and
    # it says how many and why — figures not to be trusted, or a swing
    # the measured curves do not hold at that load
    for reason in sorted(set(sweep.left_out)):
        missing = QLabel(t("plot.Ra_sweep_loads_left_out",
                           n=sweep.left_out.count(reason),
                           reason=left_out_reason(reason, t)))
        missing.setWordWrap(True)
        layout.addWidget(missing)

    rows = sweep.rows
    # (in the colours the plots of the Amplifier tab have them in)
    distortion = _plot(sweep, load, t('plot.Distortion_vs_Ra', load=load), t('plot.HD_pct'))
    distortion.addLegend()
    _draw(distortion, rows, [r["hd2"] for r in rows], COLOR_LEVEL_BAD, name=t("amp.legend_hd2"))
    # a third harmonic a row did not read is a gap in its curve, and
    # the THD of the row is its own (the second harmonic alone there)
    _draw(distortion, rows, [np.nan if r["hd3"] is None else r["hd3"] for r in rows],
          COLOR_LEVEL_GOOD, name=t("amp.legend_hd3"), connect="finite")
    _draw(distortion, rows, [r["thd"] for r in rows], COLOR_LEVEL_WARN, Qt.PenStyle.DashLine,
          name=t("amp.legend_thd"))
    power = _plot(sweep, load, t('plot.Output_power_vs_Ra', load=load), t('plot.Pout_mW'))
    _draw(power, rows, [r["pout_mw"] for r in rows], SERIES_PALETTE[4])
    for plot in (distortion, power):
        _mark_the_load(plot, sweep.load, load)
        numbers_in_the_unit_of_the_label(plot)
        layout.addWidget(plot)
    return dlg


def _plot(sweep: _Sweep, load: str, title: str, quantity: str) -> pg.PlotWidget:
    plot = pg.PlotWidget(title=title)
    plot.setLabel("left", quantity)
    plot.setLabel("bottom", t('plot.Ra_kOhm', load=load))
    plot.showGrid(x=True, y=True, alpha=DEFAULT_GRID_ALPHA)
    return plot


def _draw(plot: pg.PlotWidget, rows: List[Dict], values: List[float], color: str,
          style: Qt.PenStyle = Qt.PenStyle.SolidLine, **more: object) -> None:
    plot.plot([r["ra"] for r in rows], values,
              pen=pg.mkPen(color, width=_CURVE_WIDTH, style=style), **more)


def _mark_the_load(plot: pg.PlotWidget, load: float, name: str) -> None:
    """Where the load of the panel stands."""
    plot.addItem(pg.InfiniteLine(
        pos=load, angle=90,
        pen=pg.mkPen(COLOR_ACCENT_BLUE, width=_CURVE_WIDTH, style=Qt.PenStyle.DashLine),
        label=format_label("load", load, name=name), labelOpts={"color": COLOR_ACCENT_BLUE},
    ))


def _extremes(sweep: _Sweep, load: str) -> QLabel:
    """The load of the least distortion and that of the most power. (An
    extreme at the end of the drawn loads is no extreme found.)"""
    rows = sweep.rows
    cleanest = min(rows, key=lambda r: r["thd"])
    loudest = max(rows, key=lambda r: r["pout_mw"])
    info = QLabel(
        t('msg.Min_THD', load=load, ra=format_label("ra_value", cleanest["ra"]),
          thd=f"{cleanest['thd']:.2f}",
          hd2_only=hd2_alone_mark(cleanest, t),
          pout=significant(cleanest["pout_mw"]))
        + sweep_edge_mark(rows, cleanest, "ra", t)
        + "  |  "
        + t('msg.Max_Pout', load=load, ra=format_label("ra_value", loudest["ra"]),
            pout=significant(loudest["pout_mw"]))
        + sweep_edge_mark(rows, loudest, "ra", t)
    )
    info.setStyleSheet(STYLE_BOLD_LABEL)
    return info


def why_no_ra_sweep(params: "AmpParams", points: List[Dict],
                    points_b: Optional[List[Dict]],
                    half_swing: Optional[float],
                    left_out: List[str], run: Optional["GridSteps"] = None) -> str:
    """Why no load of the sweep of the dialog has figures, in words:
    the reason the measured curves give at the load of the panel, found
    and named as the panel finds and names it (``reason_on_curves``: the
    rest point of a transformer stage first, the figures of the reason —
    the span of the levels the line crosses, …) - else, nothing stands in
    the way of figures there, the reasons the sweep left its points out
    for: figures not to be trusted, a swing the curves do not hold. (That
    one is true of a stage with no rest point as well, and "scan to a
    higher anode voltage" became "the swing is too wide".)"""
    from app.amplifier_report import dist_error_html

    figures: Optional[Dict] = None
    if params.circuit == CIRCUIT_PP:
        # the load of the panel on the measured curves, as the sweep
        # reads them: no windings
        code = amplifier.diagnose_pp_distortion(
            points, amplifier.build_stage_load_line(
                CIRCUIT_PP, params.ub, params.pp_raa, ra_dc=params.pp_ra_dc),
            params.ug1_bias, points_b=points_b, half_swing=half_swing,
            ug2_filter=params.ug2_filter)
    else:
        line = amplifier.build_stage_load_line(
            params.circuit, params.ub, params.ra, ra_dc=params.ra_dc,
            cf_rk=params.cf_rk, cf_rl=params.cf_rl)
        code, figures = amplifier.reason_of_the_stage(
            *amplifier.reason_on_curves(points, line, params.ug1_bias, half_swing,
                                        ug2_filter=params.ug2_filter, run=run),
            points, line, params.ug1_bias, half_swing, ug2_filter=params.ug2_filter)
    if left_out and code in (None, "", DIST_ERR_UNKNOWN):
        return left_out_reasons(left_out, t)
    return dist_error_html(code, figures)
