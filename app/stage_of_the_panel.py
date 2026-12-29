"""The stage that stands on the amplifier panel, and the data it is computed on.

The analysis, the live line, the tools of the panel, the optimizer, the check
in LTspice, the exported schematic and the reports are all of ONE stage, and
take it from here: a tool that put it together on its own read another screen
level and computed another stage without a word.
"""
from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple

from PySide6.QtWidgets import QMessageBox, QWidget

from i18n_setup import t
from lm19.amplifier import select_analysis_points
from lm19.config import LampConfig, find_lamp
from lm19.constants import TOPOLOGY_TRIODE_CONNECTED
from lm19.measurements import connection_shown_by
from lm19.plotting.grids import screen_levels

if TYPE_CHECKING:
    from app.amp_control_panel import AmpControlPanel
    from app.plot_manager import PlotManager
    from lm19.amp_engine import AmpParams, AmplifierEngine
    from lm19.tube_model_base import TubeModelProtocol

# ── module local constants ──
# What of a point the amplifier analysis reads. Two sets of points that
# agree in these are the same data for an optimizer result.
_STAGE_DATA_KEYS = ("series_id", "ua", "ug1", "ug2", "ia", "ig2")
# Fields of the stage parameters the panel only shows or limits by: a stage
# that differs from another in these alone is the same stage.
_SHOWN_OR_LIMITED_BY = frozenset({"show_hd45", "show_gzp", "pa_max", "pg2_max", "pa_max_b", "pg2_max_b",
                                  "ug2_asked"})


class StageOfThePanel:
    """What the panel is set to, at a screen voltage of the series analysed."""

    def __init__(self, panel: "AmpControlPanel", engine: "AmplifierEngine", plots: "PlotManager",
                 lamps: Callable[[], List[LampConfig]]) -> None:
        """``lamps`` — the cards of the tubes (read anew by the menu)."""
        self.panel = panel
        self.engine = engine
        self.plots = plots
        self._lamps = lamps
        # the screen voltage the user gave the analysis: its series, and the
        # data that stood on the plots
        self._ug2_given: Optional[Tuple[float, Optional[int], int]] = None

    # ── the recipe ──

    def as_analysed(self) -> "AmpParams":
        """The stage on the panel as the analysis takes it: the panel snapshot
        at a screen voltage of the series analysed. The one asked for is the
        level of the list of the window, else the voltage the user gave a
        series whose points read none (``_ug2_given_for``); the list holds the
        levels of every series on the plots, and which of its own the series
        answers with the engine says (``screen_of_the_stage``): at the level
        of another tube a schematic was written that nobody had measured, and
        a triode was shown with a screen. A copy: the snapshot itself is not
        changed."""
        params = self.panel.params_snapshot()
        asked = self.level_of_the_list()
        if asked is None:
            asked = self._ug2_given_for(params.series_id)
        screen = self.engine.screen_of_the_stage(params, asked)
        known: Dict[str, float] = {} if screen is None else {"ug2_filter": screen}
        if screen is not None and screen != asked:
            known["ug2_asked"] = asked
        # the second of two different tubes is held to its own card: an EL84
        # beside an EL34 was shown against the 25 W of that one
        second = self.card_of_tube_b(params)
        if second is not None:
            known.update(pa_max_b=second.pa_max or 0.0, pg2_max_b=second.pig2_max or 0.0)
        return dataclasses.replace(params, **known) if known else params

    def level_of_the_list(self) -> Optional[float]:
        """The screen level chosen for the calculations; None - the data on
        the plots have none."""
        return self.plots.ug2_calc_level()

    def _ug2_given_for(self, series_id: Optional[int]) -> Optional[float]:
        """The screen voltage the user gave the analysis of the series
        ``series_id``, whose points read none — kept while the data on the
        plots stay. A value the panel alone was given was asked again at every
        update, and "Optimize Ra" said the analysis was cancelled."""
        if self._ug2_given is None:
            return None
        value, sid, data = self._ug2_given
        if sid != series_id or data != self.data_on_the_plots():
            return None
        return value

    def take_the_voltage_given(self, value: float, series_id: Optional[int]) -> None:
        """The user has said what the screen of a series stood at: it stays
        the series' while the data do."""
        self._ug2_given = value, series_id, self.data_on_the_plots()

    # ── one stage told from another ──

    def data_on_the_plots(self) -> int:
        """The data on the plots, told by what they hold, not by which
        objects hold them: another scan of the same size may well land in
        the memory the last one left, and the same points drawn again are
        still the same data."""
        return hash(tuple(tuple(point.get(key) for key in _STAGE_DATA_KEYS)
                          for point in self.plots.points))

    def identity(self) -> tuple:
        """The stage on the panel and what it is computed on — what a note
        of "Optimize Ra" and a check in LTspice are of: every parameter, the
        screen level of the window included, but those the panel only shows
        or limits by (``_SHOWN_OR_LIMITED_BY``); the data told by what they
        hold (``AmplifierEngine.computed_on``)."""
        params = self.as_analysed()
        stage = tuple((item.name, getattr(params, item.name))
                      for item in dataclasses.fields(params)
                      if item.name not in _SHOWN_OR_LIMITED_BY)
        return stage, self.engine.computed_on(params)

    # ── the data it is computed on ──

    def points(self, params: "AmpParams") -> List[Dict]:
        """The points the stage ``params`` is computed on."""
        return select_analysis_points(self.engine._all_points, series_id=params.series_id)

    def nothing_to_analyse(self, window: QWidget, tool: str) -> bool:
        """Whether there are no curves for a tool to work on; it is told: a
        button that does nothing must say why."""
        if self.engine.has_data:
            return False
        QMessageBox.information(window, tool, t("amp.no_data"))
        return True

    def model(self, params: "AmpParams") -> Optional["TubeModelProtocol"]:
        """The model the tools compute the analysed series with — the
        one the analysis itself takes; None means the measured curves."""
        return self.engine.ticked_model(params)

    def lacks_a_screen_voltage(self, params: "AmpParams", model: Optional["TubeModelProtocol"]) -> bool:
        """Whether the model has a screen and there is no voltage to run it
        at: at 0 V it is a tube cut off, and what a tool found there is no
        stage."""
        return model is not None and self.engine.model_screen(
            params, self.points(params), model) is None

    def screen_levels(self, params: "AmpParams") -> List[float]:
        """The screen levels of the series analysed — those a run on the
        measured curves sweeps and a run on the model takes in its range
        (the lists of the panel name them by the same rule). None for a
        screen that went along with the anode: at one voltage of it a curve
        is a point, and a run over such "levels" found no stage at all."""
        points = self.points(params)
        if connection_shown_by(points) == TOPOLOGY_TRIODE_CONNECTED:
            return []
        return screen_levels(points, self.plots.renderer.ug2_cluster_thr)

    def half_swing(self, params: "AmpParams") -> Optional[float]:
        """Drive half-swing the analysis takes for ``params`` — the
        one set on the panel or, unset, the one its method chose. An
        exported schematic is written with it: with feedback in the
        stage an unset swing is not the reach of the measured grid
        levels. ``None`` — there is nothing to analyse or no numbers."""
        if not self.engine.has_data:
            return None
        view = self.engine.compute_working_line(params)
        return (view.hd or {}).get("half_swing")

    def analysed_series(self, params: "AmpParams") -> int:
        """The measured series the stage on the panel is computed on:
        the one picked there (a model standing for the series it was
        fitted to), the current scan when that one is not on the plot.
        """
        asked = params.series_id
        if asked is None or not any(
                p.get("series_id", 0) == asked for p in self.plots.points):
            asked = 0
        return self.plots.series_model_parents.get(asked, asked)

    # ── the tubes of these data ──

    def lamp_of_series(self, sid: Optional[int]) -> Optional[LampConfig]:
        """The catalogue entry of the tube a series was measured on;
        None when its type is not known or not in the catalogue."""
        tube = self.plots.series_tube_type(sid or 0)
        return find_lamp(self._lamps(), tube) if tube else None

    def card_of_tube_b(self, params: "AmpParams") -> Optional[LampConfig]:
        """The card of the second of two different tubes in a pair; None for
        any other stage, and where that tube is not chosen or not known."""
        if not params.two_tubes or params.pp_tube_b_sid is None:
            return None
        return self.lamp_of_series(params.pp_tube_b_sid)

    def name_of_tube_b(self, params: "AmpParams") -> str:
        """The second tube of a pair made of two different ones, by the
        label of its series; "" for any other stage."""
        if not params.two_tubes or params.pp_tube_b_sid is None:
            return ""
        return (self.plots.series_name(params.pp_tube_b_sid)
                or t("report.Amp_data_series", n=params.pp_tube_b_sid))

    def data_label(self, params: "AmpParams") -> str:
        """Human label of the data the analysis actually ran on —
        mirrors ``select_analysis_points`` resolution order. A series
        without a label of its own is named in words, never by its
        number in the program: the current scan is "the current scan".
        """
        points, sid = self.engine._all_points, params.series_id
        if sid is not None and any(p.get("series_id") == sid for p in points):
            label = self.engine._series_labels.get(sid)
            if label:
                return label
            return (t("report.Amp_data_current") if sid == 0
                    else t("report.Amp_data_series", n=sid))
        if any(p.get("series_id") == 0 for p in points):
            return t("report.Amp_data_current")
        return t("report.Amp_data_all")

    def whose(self, params: "AmpParams") -> str:
        """The series the stage on the panel is computed on, and the second
        tube of a pair made of two, by their names in the lists; "" where there
        is no other on the plots to take it for."""
        names = self.plots.series_list()
        if len(names) < 2:
            return ""
        sids = [params.series_id or 0]
        if params.two_tubes and params.pp_tube_b_sid is not None:
            sids.append(params.pp_tube_b_sid)
        return " + ".join(names[sid] for sid in sids if sid in names)
