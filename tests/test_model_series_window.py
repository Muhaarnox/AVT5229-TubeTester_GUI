"""The window keeps a fitted model with its series: what the model dialog
is opened with, what it leaves on the plot, what the SPICE export takes.

The engine and plot-manager side of the same rule is pinned in
``test_model_belongs_to_series.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
from unittest.mock import MagicMock

import pytest
from PySide6.QtWidgets import QDialog

import app.export_manager as export_manager
import app.model_dialog as model_dialog
from app import plots_export
from app.main_window import MainWindow
from app.plot_manager import PlotManager
from i18n_setup import t
from lm19.amplifier.constants import CIRCUIT_PP, CIRCUIT_SE
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.tube_model_base import ScreenOnAnodeModel
from lm19.tube_sim import ScanGrid, quick_pentode, quick_triode
from tests._main_window import exports_of
from tests._plots import plot_manager
from tests._spice_rig import AModel, SpiceExport

pytestmark = [pytest.mark.smoke_ui, pytest.mark.usefixtures("qapp")]

FITTED = 4            # the series the dialog is asked to fit
SCREEN_V = 250.0


@pytest.fixture(scope="module")
def el84() -> object:
    return quick_pentode("EL84")[0]


def _manager() -> PlotManager:
    """A manager that keeps its books and draws nothing."""
    return plot_manager(refresh_lamp_combos=MagicMock(), refresh_ug2_combos=MagicMock(),
                        render_all=MagicMock())


def _tagged(points: List[Dict], sid: int) -> List[Dict]:
    return [dict(p, series_id=sid) for p in points]


def _plot(el84: object, *, tracked: bool) -> Tuple[PlotManager, ScanGrid]:
    grid = ScanGrid(
        ua=(50.0, 300.0, 50.0), ug1=(-12.0, -4.0, 4.0),
        ug2=None if tracked else (SCREEN_V, SCREEN_V, 1.0),
        ug2_track_ua=tracked, ug2_offset=0.0)
    pm = _manager()
    pm.points = _tagged(el84.generate_scan(grid), FITTED)
    pm.series_ug2_track[FITTED] = tracked
    return pm, grid


def _fit(monkeypatch, pm: PlotManager, model: object, grid: ScanGrid, *,
         radio_track: bool) -> Dict:
    """Run the model dialog of the window with a dialog that returns
    ``model``; what that dialog was opened with."""
    opened: Dict = {}

    class _Dialog:
        fit_alerts: List[str] = []

        def __init__(self, parent: object, **kwargs: object) -> None:
            opened.update(kwargs)

        def exec(self) -> object:
            return QDialog.DialogCode.Accepted

        def results_multi(self) -> List[Tuple[object, ScanGrid, str]]:
            return [(model, grid, "fit")]

    monkeypatch.setattr(model_dialog, "ModelDialog", _Dialog)
    host = MagicMock()
    host.plot_mgr = pm
    host.lamp_calc_combo.currentData.return_value = FITTED
    host.ug2_track_radio.isChecked.return_value = radio_track
    host.lamp_combo.currentText.return_value = "KT88"
    host._is_triode = False
    MainWindow._show_model_dialog(host)
    return opened


class TestFittingASeries:

    def test_a_tracked_series_is_fitted_as_one_whatever_is_armed(
        self, el84, monkeypatch,
    ) -> None:
        pm, grid = _plot(el84, tracked=True)
        opened = _fit(monkeypatch, pm, el84, grid, radio_track=False)
        assert opened["is_triode"] is False
        assert opened["scan_settings"]["ug2_track_ua"] is True

    def test_a_pentode_series_is_fitted_as_one_whatever_is_armed(
        self, el84, monkeypatch,
    ) -> None:
        pm, grid = _plot(el84, tracked=False)
        opened = _fit(monkeypatch, pm, el84, grid, radio_track=True)
        assert opened["is_triode"] is False
        assert opened["scan_settings"]["ug2_track_ua"] is False

    def test_a_triode_series_is_fitted_as_one(self, monkeypatch) -> None:
        model, points = quick_triode("12AU7")
        pm = _manager()
        pm.points = _tagged(points, FITTED)
        grid = ScanGrid(ua=(50.0, 300.0, 50.0), ug1=(-12.0, -4.0, 4.0),
                        ug2=None)
        opened = _fit(monkeypatch, pm, model, grid, radio_track=False)
        assert opened["is_triode"] is True
        assert opened["scan_settings"]["ug2_track_ua"] is False

    @pytest.mark.parametrize("known, offered", [("EL84", "EL84"), ("", "KT88")])
    def test_the_tube_of_the_series_is_the_first_offered(
        self, el84, monkeypatch, known: str, offered: str,
    ) -> None:
        """... that of the next run where the series says none."""
        pm, grid = _plot(el84, tracked=False)
        monkeypatch.setattr(pm.series, "tube_type", lambda sid: known if sid == FITTED else "")
        assert _fit(monkeypatch, pm, el84, grid, radio_track=False)["tube"] == offered

    def test_the_points_handed_over_are_those_of_the_series(
        self, el84, monkeypatch,
    ) -> None:
        pm, grid = _plot(el84, tracked=False)
        pm.points += [{"ua": 1.0, "ug1": -1.0, "ia": 1.0, "series_id": 9}]
        opened = _fit(monkeypatch, pm, el84, grid, radio_track=False)
        assert opened["points"] and {
            p["series_id"] for p in opened["points"]} == {FITTED}

    def test_the_model_is_tied_to_the_series_it_was_fitted_to(
        self, el84, monkeypatch,
    ) -> None:
        pm, grid = _plot(el84, tracked=False)
        _fit(monkeypatch, pm, el84, grid, radio_track=False)
        (model_sid,) = pm.series_models
        assert model_sid != FITTED
        assert pm.series_model_parents == {model_sid: FITTED}
        assert pm.series_models[model_sid] is el84

    def test_a_pentode_model_of_a_tracked_series_is_kept_pinned(
        self, el84, monkeypatch,
    ) -> None:
        pm, grid = _plot(el84, tracked=True)
        _fit(monkeypatch, pm, el84, grid, radio_track=False)
        (stored,) = pm.series_models.values()
        assert isinstance(stored, ScreenOnAnodeModel)
        assert stored.pentode_model is el84
        assert stored.offset == pytest.approx(0.0)
        # the curves it left on the plot are those of the scan
        (model_sid,) = pm.series_models
        drawn = [p for p in pm.points if p["series_id"] == model_sid]
        assert drawn and all(
            p["ia"] == pytest.approx(stored.ia(p["ua"], p["ug1"]))
            for p in drawn)


class TestExportingASeries:
    """The export fits a series in the mode of that series and, asked
    for the loaded model, takes the one that belongs to it."""

    @staticmethod
    def _export(monkeypatch, tmp_path: Path, *, source: int, loaded: bool,
                **kwargs: object) -> Dict:
        """The mode of the fit made, or the model written as it is."""
        out = SpiceExport(monkeypatch, tmp_path, source=source, loaded=loaded)
        export_manager.export_spice(
            parent=None, points=[{"ua": 1.0, "ug1": -1.0, "ia": 1.0}],
            tube_type="T1", topology=TOPOLOGY_PENTODE,
            series_labels={0: "scan", 1: "overlay", 2: "m0", 3: "m1"},
            **kwargs)
        return {**{"topology": mode for _file, _points, mode in out.fits},
                **{"model": model for _file, model in out.as_is}}

    def test_the_fit_takes_the_mode_of_the_series(
        self, monkeypatch, tmp_path,
    ) -> None:
        modes = {0: TOPOLOGY_TRIODE_CONNECTED, 1: TOPOLOGY_TRIODE}
        for source, mode in modes.items():
            seen = self._export(
                monkeypatch, tmp_path, source=source, loaded=False,
                topology_of=modes.__getitem__)
            assert seen == {"topology": mode}

    def test_without_a_per_series_answer_the_given_mode_holds(
        self, monkeypatch, tmp_path,
    ) -> None:
        seen = self._export(monkeypatch, tmp_path, source=0, loaded=False)
        assert seen == {"topology": TOPOLOGY_PENTODE}

    def test_the_loaded_model_is_the_one_fitted_to_the_source(
        self, monkeypatch, tmp_path,
    ) -> None:
        first, second = AModel(), AModel()
        for source, expected in ((0, first), (1, second)):
            seen = self._export(
                monkeypatch, tmp_path, source=source, loaded=True,
                series_models={2: first, 3: second},
                series_model_parents={2: 0, 3: 1})
            assert seen == {"model": expected}

    def test_a_model_series_exports_itself(
        self, monkeypatch, tmp_path,
    ) -> None:
        first, second = AModel(), AModel()
        seen = self._export(
            monkeypatch, tmp_path, source=3, loaded=True,
            series_models={2: first, 3: second},
            series_model_parents={2: 0, 3: 1})
        assert seen == {"model": second}

    def test_the_latest_fit_of_the_source_is_exported(
        self, monkeypatch, tmp_path,
    ) -> None:
        first, second = AModel(), AModel()
        seen = self._export(
            monkeypatch, tmp_path, source=0, loaded=True,
            series_models={2: first, 3: second},
            series_model_parents={2: 0, 3: 0})
        assert seen == {"model": second}

    def test_a_pinned_model_exports_the_pentode_model_in_it(
        self, el84, monkeypatch, tmp_path,
    ) -> None:
        seen = self._export(
            monkeypatch, tmp_path, source=0, loaded=True,
            series_models={2: ScreenOnAnodeModel(el84, 0.0)},
            series_model_parents={2: 0})
        assert seen == {"model": el84}

    def test_a_loaded_model_goes_with_the_screen_of_the_scan_it_is_of(
        self, monkeypatch, tmp_path,
    ) -> None:
        """Of each tube of a pair its own: one was measured with its screen
        on the anode, the other is a triode."""
        out = SpiceExport(monkeypatch, tmp_path, file="pair.sub", circuit=CIRCUIT_PP,
                          source=1, tube_a=1, tube_b=5, loaded=True)
        tied = [{"ua": ua, "ug1": -1.0, "ia": 10.0, "ug2": ua, "ig2": 2.0, "series_id": 1,
                 "ug2_mode": TOPOLOGY_TRIODE_CONNECTED} for ua in (100.0, 200.0)]
        triode = [{"ua": ua, "ug1": -1.0, "ia": 10.0, "series_id": 5,
                   "ug2_mode": TOPOLOGY_TRIODE} for ua in (100.0, 200.0)]
        export_manager.export_spice(
            parent=None, points=tied, tube_type="T1", all_points=tied + triode,
            series_models={2: AModel(), 6: AModel()}, series_model_parents={2: 1, 6: 5})
        assert out.with_the_screen == [pytest.approx(1.2), 1.0]

    def test_the_dialog_is_told_whose_tube_a_model_is(
        self, el84, monkeypatch, tmp_path,
    ) -> None:
        """A model fitted to a series is that tube once more, and makes no pair
        with it; one of the reference is a tube of its own."""
        out = SpiceExport(monkeypatch, tmp_path)
        export_manager.export_spice(
            parent=None, points=[{"ua": 1.0, "ug1": -1.0, "ia": 1.0}], tube_type="T1",
            series_labels={0: "scan", 1: "overlay", 2: "m0", 3: "m1"},
            series_models={2: AModel(), 3: el84}, series_model_parents={2: 0, 3: 1})
        (handed,) = out.asked
        assert handed["fitted_to"] == {2: 0}

    def test_the_window_hands_both_over(self, monkeypatch) -> None:
        seen: Dict = {}
        monkeypatch.setattr(plots_export, "export_spice",
                            lambda **kwargs: seen.update(kwargs))
        plots = MagicMock()
        exports_of(plots).spice()
        assert seen["topology_of"] == plots.series_topology
        assert seen["series_model_parents"] is plots.series_model_parents
        assert seen["series_models"] is plots.series_models

    @staticmethod
    def _pair(monkeypatch, tmp_path: Path, *, loaded: bool,
              **kwargs: object) -> List[Tuple[str, object]]:
        """Export a mismatched pair (tube A series 1, tube B series 5);
        what was written for each tube: the model, or the mode of the
        fit."""
        out = SpiceExport(monkeypatch, tmp_path, file="pair.sub", circuit=CIRCUIT_PP,
                          source=1, tube_a=1, tube_b=5, loaded=loaded)
        all_points = [
            {"ua": 1.0, "ug1": -1.0, "ia": 1.0, "series_id": 1},
            {"ua": 2.0, "ug1": -1.0, "ia": 2.0, "series_id": 5},
        ]
        export_manager.export_spice(
            parent=None, points=all_points[:1], tube_type="T1",
            topology=TOPOLOGY_PENTODE, all_points=all_points, **kwargs)
        return [*((file, mode) for file, _points, mode in out.fits), *out.as_is]

    def test_both_tubes_of_a_pair_are_fitted_in_their_own_mode(
        self, monkeypatch, tmp_path,
    ) -> None:
        modes = {1: TOPOLOGY_TRIODE_CONNECTED, 5: TOPOLOGY_TRIODE}
        written = self._pair(monkeypatch, tmp_path, loaded=False,
                             topology_of=modes.__getitem__)
        assert written == [("pair.sub", TOPOLOGY_TRIODE_CONNECTED),
                           ("pair_B.sub", TOPOLOGY_TRIODE)]

    def test_both_tubes_of_a_pair_export_the_models_fitted_to_them(
        self, monkeypatch, tmp_path,
    ) -> None:
        of_a, of_b = AModel(), AModel()
        written = self._pair(
            monkeypatch, tmp_path, loaded=True,
            series_models={8: of_a, 9: of_b},
            series_model_parents={8: 1, 9: 5})
        assert written == [("pair.sub", of_a), ("pair_B.sub", of_b)]


# ── a fit is made to measured points ──

SCAN, MEASURED, OTHER, MODEL, MODEL_B, ABSENT = 0, 1, 5, 3, 7, 9
MODES = {SCAN: TOPOLOGY_TRIODE, MEASURED: TOPOLOGY_TRIODE_CONNECTED,
         OTHER: TOPOLOGY_TRIODE, MODEL: TOPOLOGY_PENTODE,
         MODEL_B: TOPOLOGY_PENTODE, ABSENT: TOPOLOGY_PENTODE}
# how many points each series has on the plot: no two alike
ON_THE_PLOT = {SCAN: 4, MEASURED: 3, OTHER: 2, MODEL: 6, MODEL_B: 5}


def _of(sid: int) -> List[Dict]:
    return [{"ua": 50.0 * (i + 1), "ug1": -2.0, "ia": sid + i,
             "series_id": sid} for i in range(ON_THE_PLOT.get(sid, 0))]


def _all_points() -> List[Dict]:
    return [p for sid in ON_THE_PLOT for p in _of(sid)]


def _spice(monkeypatch, tmp_path: Path, *, chosen: int, loaded: bool,
           tube_b: Optional[int] = None, schematic: bool = False,
           **kwargs: object) -> SpiceExport:
    """Export with ``chosen`` picked as the source (and ``tube_b`` as
    the second tube of a pair) on a plot of ``_all_points()``."""
    out = SpiceExport(monkeypatch, tmp_path, source=chosen, tube_a=chosen, tube_b=tube_b,
                      circuit=CIRCUIT_SE if tube_b is None else CIRCUIT_PP,
                      loaded=loaded, test_schematic=schematic)
    export_manager.export_spice(
        parent=None, points=_of(SCAN), tube_type="T1",
        topology=TOPOLOGY_PENTODE, all_points=_all_points(),
        series_labels={MEASURED: "overlay", MODEL: "model"},
        topology_of=MODES.__getitem__, **kwargs)
    return out


class TestAFitIsMadeToMeasuredPoints:
    """The curves a model left on the plot are that model: a fit to
    them reports its error against itself. A model picked as the source
    stands for the series it was fitted to."""

    @pytest.mark.parametrize("parent", [SCAN, MEASURED])
    def test_a_model_picked_as_the_source_is_fitted_to_its_measurement(
        self, monkeypatch, tmp_path, parent: int,
    ) -> None:
        out = _spice(monkeypatch, tmp_path, chosen=MODEL, loaded=False,
                     series_models={MODEL: AModel()},
                     series_model_parents={MODEL: parent})
        assert out.fits == [("m.sub", _of(parent), MODES[parent])]
        assert not out.as_is and not out.warned

    def test_a_measured_series_is_fitted_to_its_own_points(
        self, monkeypatch, tmp_path,
    ) -> None:
        out = _spice(monkeypatch, tmp_path, chosen=MEASURED, loaded=False,
                     series_models={MODEL: AModel()},
                     series_model_parents={MODEL: SCAN})
        assert out.fits == [("m.sub", _of(MEASURED), MODES[MEASURED])]

    @pytest.mark.parametrize("parents", [{}, {MODEL: ABSENT}])
    def test_a_model_with_no_measurement_on_the_plot_is_not_fitted(
        self, monkeypatch, tmp_path, parents: Dict[int, int],
    ) -> None:
        out = _spice(monkeypatch, tmp_path, chosen=MODEL, loaded=False,
                     series_models={MODEL: AModel()},
                     series_model_parents=parents)
        assert out.warned == [t("msg.Spice_series_is_model")]
        assert not out.fits and not out.as_is and not out.told

    def test_a_measured_series_without_points_is_told_as_empty(
        self, monkeypatch, tmp_path,
    ) -> None:
        out = _spice(monkeypatch, tmp_path, chosen=ABSENT, loaded=False,
                     series_models={MODEL: AModel()},
                     series_model_parents={MODEL: SCAN})
        assert out.warned == [
            t("msg.Spice_series_empty", sid=str(ABSENT))]
        assert not out.fits and not out.as_is and not out.told

    def test_a_model_written_as_it_is_sizes_the_schematic_by_the_measured(
        self, monkeypatch, tmp_path,
    ) -> None:
        model = AModel()
        out = _spice(monkeypatch, tmp_path, chosen=MODEL, loaded=True,
                     schematic=True, series_models={MODEL: model},
                     series_model_parents={MODEL: MEASURED})
        assert out.as_is == [("m.sub", model)] and not out.fits
        assert out.sized_by == [_of(MEASURED)]

    def test_a_model_with_no_measurement_is_still_written_as_it_is(
        self, monkeypatch, tmp_path,
    ) -> None:
        model = AModel()
        out = _spice(monkeypatch, tmp_path, chosen=MODEL, loaded=True,
                     schematic=True, series_models={MODEL: model},
                     series_model_parents={})
        assert out.as_is == [("m.sub", model)]
        assert not out.fits and not out.warned
        assert out.sized_by == [_of(MODEL)]

    def test_the_second_tube_of_a_pair_is_fitted_to_its_measurement(
        self, monkeypatch, tmp_path,
    ) -> None:
        out = _spice(monkeypatch, tmp_path, chosen=MEASURED,
                     tube_b=MODEL_B, loaded=False,
                     series_models={MODEL_B: AModel()},
                     series_model_parents={MODEL_B: OTHER})
        assert out.fits == [
            ("m.sub", _of(MEASURED), MODES[MEASURED]),
            ("m_B.sub", _of(OTHER), MODES[OTHER])]

    def test_a_second_tube_with_no_measurement_is_told_as_missing(
        self, monkeypatch, tmp_path,
    ) -> None:
        out = _spice(monkeypatch, tmp_path, chosen=MEASURED,
                     tube_b=MODEL_B, loaded=False,
                     series_models={MODEL_B: AModel()},
                     series_model_parents={})
        assert [name for name, _, _ in out.fits] == ["m.sub"]
        (told,) = out.told
        assert t("msg.Spice_pp_tube_b_missing", name="m_B.sub") in told

    def test_a_second_tube_with_no_measurement_is_written_as_it_is(
        self, monkeypatch, tmp_path,
    ) -> None:
        of_a, of_b = AModel(), AModel()
        out = _spice(monkeypatch, tmp_path, chosen=MEASURED,
                     tube_b=MODEL_B, loaded=True,
                     series_models={MODEL: of_a, MODEL_B: of_b},
                     series_model_parents={MODEL: MEASURED})
        assert out.as_is == [("m.sub", of_a), ("m_B.sub", of_b)]
        assert not out.fits
        (told,) = out.told
        assert t("msg.Spice_pp_tube_b_missing", name="m_B.sub") not in told


# ── the curves of a model are no measurement ──

class TestTheCurvesOfAModelAreNoMeasurement:
    """What File -> Export takes off the plot: measured points."""

    @staticmethod
    def _points_of(*sids: int, models: Tuple[int, ...] = ()) -> List[Dict]:
        pm = _manager()
        pm.points = [p for sid in sids for p in _of(sid)]
        pm.series_models = {sid: AModel() for sid in models}
        return exports_of(pm).measured_points()

    def test_without_a_scan_the_measured_series_are_exported(self) -> None:
        points = self._points_of(MEASURED, OTHER, MODEL, MODEL_B,
                                 models=(MODEL, MODEL_B))
        assert points == _of(MEASURED) + _of(OTHER)

    def test_with_a_scan_the_scan_alone_is_exported(self) -> None:
        points = self._points_of(MEASURED, SCAN, MODEL, models=(MODEL,))
        assert points == _of(SCAN)

    def test_a_plot_of_models_alone_has_nothing_to_export(self) -> None:
        assert self._points_of(MODEL, models=(MODEL,)) == []

    def test_the_csv_export_takes_them(self, monkeypatch) -> None:
        seen: Dict = {}
        monkeypatch.setattr(plots_export, "export_csv",
                            lambda **kwargs: seen.update(kwargs))
        exports = exports_of(_manager())
        monkeypatch.setattr(exports, "measured_points", lambda: _of(MEASURED))
        exports.csv()
        assert seen["points"] == _of(MEASURED)

    def test_the_spice_export_takes_them(self, monkeypatch) -> None:
        seen: Dict = {}
        monkeypatch.setattr(plots_export, "export_spice",
                            lambda **kwargs: seen.update(kwargs))
        exports, taken = exports_of(_manager()), _of(MEASURED)
        monkeypatch.setattr(exports, "measured_points", lambda: taken)
        exports.spice()
        assert seen["points"] is taken

    def test_the_utd_export_takes_them(self, monkeypatch) -> None:
        plots = MagicMock(**{"series_tube_type.return_value": "EL84", "series_lamp_id.return_value": "",
                             "series_topology.return_value": TOPOLOGY_PENTODE, "series_meta": {}})
        exports = exports_of(plots)
        monkeypatch.setattr(exports, "measured_points", lambda: _of(MEASURED))
        sources = exports.utd_sources()
        assert [source.points for source in sources] == [_of(MEASURED)]
