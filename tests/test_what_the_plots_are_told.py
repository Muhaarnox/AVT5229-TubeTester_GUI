"""The plots are told all that is asked of them: of the series, of the limits.

A drawing takes ready objects, and each of their fields has a value it can do
with. One that nobody fills in is drawn by that, and nothing fails: a width that
changes nothing, a measurement without its name.
"""
from __future__ import annotations

from dataclasses import MISSING, fields
from typing import Any, Dict, Set

import pytest

from app.main_window import MainWindow
from app.plotting.curve_families import NominalSlope
from app.plotting.legend import LEGEND_MODE_KEYS
from app.plotting.line_plot import SeriesShown
from app.plotting.overlays import PlaceLimits, ScreenLimit, TubeLimits
from i18n_setup import t
from lm19.config import find_lamp
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED
from lm19.label_formats import PARTS_SEPARATOR
from lm19.plotting.grids import GridSteps
from lm19.tube_model_base import ScanGrid
from lm19.tube_sim import load_model
from tests._plots import Drawings
from tests._tubes_to_match import scan

pytestmark = pytest.mark.smoke_ui

PENTODE, TIED, TRIODE, MODEL = 1, 2, 3, 4
UB_V = 222.0
GRID = ScanGrid(ua=(50.0, 300.0, 50.0), ug1=(-11.0, -5.0, 2.0), ug2=(250.0, 250.0, 1.0))
# Everything a drawing is told of the series, set to what it is not by itself.
OF_THE_SERIES: Dict[str, Any] = {
    "labels": {PENTODE: "one", TIED: "two", TRIODE: "three", MODEL: "a model"},
    "tubes": {PENTODE: "EL84 L1", TIED: "EL84 L2", TRIODE: "ECC82 L3"},
    "modes": {PENTODE: TOPOLOGY_PENTODE, TIED: TOPOLOGY_TRIODE_CONNECTED, TRIODE: TOPOLOGY_TRIODE,
              MODEL: TOPOLOGY_PENTODE},
    "ids": [PENTODE, TIED, TRIODE, MODEL], "models": {MODEL}, "following": {TIED, TRIODE},
    "colors": {PENTODE: "#336699"}, "families": False, "line_width": 3.5, "pen_style": 2, "markers": True,
    "marker_size": 11, "grid_steps": {PENTODE: GridSteps(-11.0, 2.0)}, "legend_hidden": True}


def _by_itself(field: Any) -> Any:
    return field.default if field.default is not MISSING else field.default_factory()


@pytest.fixture
def told(window: MainWindow) -> Drawings:
    """What the three plots of lines are told of a pentode, of the same tube
    with its screen on the anode, of a triode and of a model, everything about
    them set by hand."""
    grids = (-11.0, -9.0, -7.0, -5.0)
    shapes = {PENTODE: ("EL84", scan(grids)), TIED: ("EL84", scan(grids, ug2=None)),
              TRIODE: ("ECC82", [dict(p, ug2=0.0, ig2=0.0) for p in scan(grids)])}
    points = [dict(p, series_id=sid, lamp_type=tube, lamp_id=f"L{sid}")
              for sid, (tube, taken) in shapes.items() for p in taken]
    window.lamp_combo.setCurrentText("EL84")
    window.amp_control_panel.ub_spin.setValue(UB_V)
    window.plot_line_width.setValue(3.5)
    window.overlay_pen_style.setCurrentIndex(2)
    window.series_markers_cb.setChecked(True)
    window.series_marker_size.setValue(11)
    window.legend_toggle_btn.click()
    window.curves_y_combo.setCurrentText("Ia")
    window.curves_x_combo.setCurrentText("Ug1")
    plots = window.plot_mgr
    window._on_compare_show_main_plot(
        points, {PENTODE: "one", TIED: "two", TRIODE: "three"}, {PENTODE: "#336699"},
        {PENTODE: False, TIED: True, TRIODE: True},
        {PENTODE: {"scan": {"ug1": {"start": -11.0, "stop": -5.0, "step": 2.0}}}})
    shown = plots.series
    shown.models[MODEL], shown.model_parents[MODEL], shown.grids[MODEL] = load_model("EL84"), PENTODE, GRID
    shown.labels[MODEL] = "a model"
    shown.points = [*plots.points, *(dict(p, series_id=MODEL) for p in scan(grids))]
    watched = Drawings(window.plot_renderer)
    plots.refresh_lamp_combos()
    plots.render_all()
    return watched


def test_of_the_series(told: Drawings) -> None:
    assert set(OF_THE_SERIES) == {field.name for field in fields(SeriesShown)}
    # (a field left as it is by itself would not be missed below)
    assert [field.name for field in fields(SeriesShown) if OF_THE_SERIES[field.name] == _by_itself(field)] == []
    for name, series in zip(("2D", "Transfer", "Curves"), told.series(), strict=True):
        assert {field.name: getattr(series, field.name) for field in fields(SeriesShown)} == OF_THE_SERIES, name


def test_of_what_is_beside_them(told: Drawings, window: MainWindow) -> None:
    on_2d, transfer, curves = (drawing.call_args for drawing in told.each)
    assert set(on_2d.kwargs["models"]) == {MODEL} and on_2d.kwargs["grids"] == {MODEL: GRID}
    assert on_2d.kwargs["zone_rect"] == {bound: getattr(window, f"zone_{bound}").value()
                                         for bound in ("ua_min", "ua_max", "ug1_min", "ug1_max")}
    # (an EL84 is chosen for the next run)
    assert on_2d.kwargs["zone_of"] == [PENTODE, TIED, MODEL]
    slices = window.transfer_ua_combo
    assert transfer.kwargs == {"ua_values": slices.checked_values(), "ua_levels": slices.all_values(), "ub_ref": UB_V}
    assert 0 < len(slices.checked_values()) < len(slices.all_values())
    assert curves.args[1:3] == ("Ia", "Ug1")
    el84, ecc82 = (find_lamp(window.lamps, tube) for tube in ("EL84", "ECC82"))

    def of_an_el84(slope: float, sids: Set[int], mode: str) -> NominalSlope:
        return NominalSlope(slope, frozenset(sids), f"EL84{PARTS_SEPARATOR}{t(LEGEND_MODE_KEYS[mode])}")

    tied = el84.triode_connected
    assert curves.kwargs == {"nominal_slopes": [
        of_an_el84(el84.s, {PENTODE, MODEL}, TOPOLOGY_PENTODE),
        *([of_an_el84(tied.s, {TIED}, TOPOLOGY_TRIODE_CONNECTED)] if tied is not None and tied.s > 0 else []),
        NominalSlope(ecc82.s, frozenset({TRIODE}), "ECC82")], "ub_ref": UB_V, "screenless": {TRIODE}}


def test_of_the_limits_that_are_ticked(told: Drawings, window: MainWindow) -> None:
    on_2d = told.each[0]
    assert on_2d.call_args.kwargs["limits"] == TubeLimits(chosen="EL84", fitted_to={MODEL: PENTODE})
    typed = {"pa_max": 11.0, "ua_max": 280.0, "ia_max_limit": 44.0, "pg2_max": 1.5}
    for limit, value in typed.items():
        getattr(window, f"{limit}_input").setValue(value)
        getattr(window, f"{limit}_cb").setChecked(True)
    own, ecc82 = on_2d.call_args.kwargs["limits"], find_lamp(window.lamps, "ECC82")
    # (what is typed is of the tube chosen; the triode has the limits of its card)
    typed_in = PlaceLimits("EL84", 11.0, 280.0, 44.0)
    assert own.places == {PENTODE: typed_in, TIED: typed_in, MODEL: typed_in, TRIODE: PlaceLimits(
        "ECC82", ecc82.pa_max or 0.0, ecc82.ua_max_limit or 0.0, ecc82.ia_max_limit or 0.0)}
    # (a triode has no screen, a model no readings)
    assert own.screens == dict.fromkeys((PENTODE, TIED), ScreenLimit(1.5))
    # ... and of another tube than the one chosen for the next run
    window.lamp_calc_combo.setCurrentIndex(window.lamp_calc_combo.findData(TIED))
    window.lamp_combo.setCurrentText("ECC83")
    window.plot_mgr.render_all()
    other, card = on_2d.call_args.kwargs["limits"], find_lamp(window.lamps, "EL84")
    assert other.chosen == "ECC83"
    assert (other.places[TIED].tube, other.places[TIED].pa_max) == ("EL84", card.pa_max)
    assert other.screens == dict.fromkeys((PENTODE, TIED), ScreenLimit(card.pig2_max, "EL84"))
    assert [field.name for field in fields(TubeLimits)
            if all(getattr(limits, field.name) == _by_itself(field) for limits in (own, other))] == []
