"""S/R/K measured on the tube stand beside those of the stage.

The documents promise the check and advise to measure S, R and K for it; the
measured ones never came to the amplifier. They come when they are of the tube
of the stage, taken in the connection of its curves, and stand for the point
the stage rests at. S and R read off the curves of the scan are no measurement
of their own: they are the very slopes the stage is computed on.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import pytest
from PySide6.QtCore import QSignalBlocker

from app.main_window import MainWindow
from app.srk_widget import MeasuredOn
from i18n_setup import t
from lm19.amp_engine import AmplifierEngine, AmpParams, SourceResult
from lm19.amplifier.constants import (
    CIRCUIT_PP, CIRCUIT_SE, CIRCUIT_SE_XFMR, Q_WINDOW_UA_V, Q_WINDOW_UG1_V,
    SRK_CHECK_DIVERGENCE, SRK_CHECK_OK,
)
from lm19.constants import (
    MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS, SRK_METHOD_COMPUTED, SRK_METHOD_MEASURED,
    TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED,
)
from tests._fixtures import LawTriode, make_triode_points

# ── module local constants ──
# A stage behind a transformer rests next to its supply.
UB, BIAS = 250.0, -8.0
TUBE = LawTriode()
# what the measurement gave: S and R of the tube as it is, each a little off
S_AT_REST, R_AT_REST = 1.05 * TUBE.s(UB, BIAS), 0.95 * TUBE.r(UB, BIAS)
THE_LINE = "S/R/K"


@pytest.fixture(autouse=True)
def _no_load_plot(monkeypatch: pytest.MonkeyPatch) -> None:
    """The plot against the load is not looked at here, and takes seconds."""
    monkeypatch.setattr(AmplifierEngine, "_load_plot", lambda *_a, **_k: [])


def _measured(ua: float = UB, ug1: float = BIAS, s: float = S_AT_REST,
              method: str = SRK_METHOD_MEASURED) -> Dict:
    """The part of a record S/R/K come in, taken around a point."""
    zone = {"ua_min": ua - 10.0, "ua_max": ua + 10.0,
            "ug1_min": ug1 - 0.2, "ug1_max": ug1 + 0.2}
    return {"srk": {"s": s, "r": R_AT_REST, "k": s * R_AT_REST}, "srk_method": method,
            "_zone": {**zone, "ug2": 0.0}, "zone": zone}


def _points(sid: int) -> List[Dict]:
    return [dict(p, lamp_type="ECC82", lamp_id="L1") for p in make_triode_points(series_id=sid)]


def _show(window: MainWindow, record: Dict) -> None:
    window._on_compare_show_main_plot(
        _points(1), {1: "file"}, {}, {},
        {1: {"tube_type": "ECC82", "lamp_id": "L1", "name": "file", **record}})


def _stage(window: MainWindow, circuit: str = CIRCUIT_SE_XFMR) -> None:
    panel = window.amp_control_panel
    with QSignalBlocker(panel):         # (one analysis, of the whole of it)
        panel.circuit_combo.setCurrentIndex(panel.circuit_combo.findData(circuit))
        for spin, value in ((panel.ub_spin, UB), (panel.ra_spin, 20.0), (panel.pp_raa_spin, 20.0),
                            (panel.ug1_spin, BIAS), (panel.swing_spin, 2.0)):
            spin.setValue(value)
    panel.settings_changed.emit()


def _lines(window: MainWindow) -> List[str]:
    html = window.amp_control_panel.results_label.text()
    return [line for line in html.split("<br>") if THE_LINE in line]


def _beside(window: MainWindow) -> Optional[str]:
    """The line with both, where there is one."""
    return next((line for line in _lines(window) if f"{BIAS:g}".strip("-") in line
                 and "Ri=" in line), None)


@pytest.mark.smoke_ui
class TestTheRecordOfTheMeasurementShown:

    def test_what_was_measured_at_the_rest_point_stands_beside_the_stage(self, window) -> None:
        _show(window, _measured())
        _stage(window)
        line = _beside(window)
        assert line is not None
        assert f"S={S_AT_REST:.2f}" in line and f"Ri={R_AT_REST:.2f}" in line
        # ... with the ones computed there, within what the curves are read to
        source = window.amplifier.result.per_source[SOURCE_MEASUREMENTS]
        assert source.stage["gm"] == pytest.approx(TUBE.s(UB, BIAS), rel=0.05)
        assert f"S={source.stage['gm']:.2f}" in line
        # the tag of the gain says the two agree, and what the first come from
        gain = next(text for text in _lines(window) if text is not line)
        assert t("amp.method_tag_numerical") in gain and t("amp.method_srk_ok") in gain

    @pytest.mark.parametrize("circuit", [CIRCUIT_SE_XFMR, CIRCUIT_PP])
    def test_in_the_panel_of_every_stage_that_rests_there(self, window, circuit) -> None:
        _show(window, _measured())
        _stage(window, circuit)
        assert _beside(window) is not None

    @pytest.mark.parametrize("record", [
        _measured(ua=150.0), _measured(ug1=-5.0), _measured(method=SRK_METHOD_COMPUTED), {}],
        ids=["at another anode voltage", "at another bias", "read off the scan", "none"])
    def test_others_are_no_check_of_it(self, window, record) -> None:
        _show(window, record)
        _stage(window)
        assert window.amplifier.result.per_source[SOURCE_MEASUREMENTS].stage is not None
        assert _lines(window) == []

    def test_a_stage_that_rests_elsewhere_has_them_not(self, window) -> None:
        """The same tube on a resistor: it rests far below the supply."""
        _show(window, _measured())
        _stage(window, CIRCUIT_SE)
        assert _lines(window) == []

    def test_those_far_from_the_computed_are_marked(self, window) -> None:
        _show(window, _measured(s=0.5 * S_AT_REST))
        _stage(window)
        source = window.amplifier.result.per_source[SOURCE_MEASUREMENTS]
        assert source.stage["srk_check"] == SRK_CHECK_DIVERGENCE
        assert _beside(window) is not None
        assert "\u26a0" in next(text for text in _lines(window) if "Ri=" not in text)


@pytest.mark.smoke_ui
class TestMeasuredByTheButtonAfterTheScan:

    @pytest.fixture
    def scanned(self, window: MainWindow) -> MainWindow:
        window.lamp_combo.setCurrentIndex(window.lamp_combo.findText("ECC82"))
        window.plot_mgr.points = make_triode_points(series_id=0)
        window.plot_mgr.scan_tube_type = "ECC82"
        window.records.scan = {"tube_type": "ECC82", "lamp_id": "L1",
                                  **_measured(method=SRK_METHOD_COMPUTED)}
        window.records.srk_of_the_scan = window.srk.srk_results
        window.records.srk_measured_on = MeasuredOn("ECC82", "L1", 1, "")
        window.srk._mode_of_run = TOPOLOGY_TRIODE
        window.plot_mgr.refresh_lamp_combos()
        window.plot_mgr.render_all()
        _stage(window)
        assert _lines(window) == []
        return window

    @staticmethod
    def _results() -> List[Dict]:
        zone = _measured()["zone"]
        return [{"s": S_AT_REST, "r": R_AT_REST, "k": S_AT_REST * R_AT_REST, "points": [],
                 "zone": dict(zone)}]

    def _the_button_measures(self, window: MainWindow) -> None:
        window.srk._zone_of_run = dict(_measured()["_zone"])
        window.srk._take_the_results(self._results())
        assert window.srk.srk_results

    def test_they_come_to_the_stage_at_once_and_leave_it(self, scanned) -> None:
        self._the_button_measures(scanned)
        assert _beside(scanned) is not None
        scanned.srk.forget_the_results()
        assert _lines(scanned) == []

    def test_those_of_the_next_lamp_do_not(self, scanned) -> None:
        scanned.records.srk_measured_on = MeasuredOn("ECC82", "L2", 1, "")
        self._the_button_measures(scanned)
        assert _lines(scanned) == []

    def test_nor_those_of_another_connection(self, scanned) -> None:
        scanned.srk._mode_of_run = TOPOLOGY_TRIODE_CONNECTED
        self._the_button_measures(scanned)
        assert _lines(scanned) == []


# ── the rule of nearness, in the engine ──

def _asked_of(ua: float = UB, ug1: float = BIAS, *, points: Optional[List[Dict]] = None,
              model: Optional[object] = None, s: float = S_AT_REST, **zone: object) -> SourceResult:
    """The stage computed with S/R/K measured around a point."""
    from lm19.analysis import MeasuredSrk, Zone
    engine = AmplifierEngine()
    engine.set_data(
        points or make_triode_points(series_id=1), series_models={1: model} if model else None,
        srk={1: [MeasuredSrk(s, R_AT_REST, None, Zone(
            ua - 10.0, ua + 10.0, ug1 - 0.2, ug1 + 0.2, **{"is_triode": True, **zone}))]})
    source = MODEL_TYPE_KOREN if model else SOURCE_MEASUREMENTS
    result = engine.analyze(AmpParams(circuit=CIRCUIT_SE_XFMR, ub=UB, ra=20.0, ra_dc=0.05,
                                      ug1_bias=BIAS, half_swing=2.0, series_id=1,
                                      sources=[source]))
    return result.per_source[source]


class TestHowNearIsNear:

    # the drop of the rest current on the winding
    REST_UA = UB - 0.05 * TUBE.ia(UB, BIAS)

    @pytest.mark.parametrize("off, near", [
        (0.0, True), (Q_WINDOW_UA_V - 0.5, True), (Q_WINDOW_UA_V + 0.5, False),
        (0.5 - Q_WINDOW_UA_V, True), (-0.5 - Q_WINDOW_UA_V, False)])
    def test_along_the_anode(self, off: float, near: bool) -> None:
        assert (_asked_of(ua=self.REST_UA + off).srk is not None) is near

    @pytest.mark.parametrize("off, near", [
        (Q_WINDOW_UG1_V - 0.05, True), (Q_WINDOW_UG1_V + 0.05, False),
        (0.05 - Q_WINDOW_UG1_V, True), (-0.05 - Q_WINDOW_UG1_V, False)])
    def test_along_the_grid(self, off: float, near: bool) -> None:
        assert (_asked_of(ug1=BIAS + off).srk is not None) is near

    @pytest.mark.parametrize("ug2, near", [(250.0, True), (246.0, True), (240.0, False)])
    def test_at_the_screen(self, ug2: float, near: bool) -> None:
        screened = [dict(p, ug2=250.0, ig2=1.0) for p in make_triode_points(series_id=1)]
        source = _asked_of(points=screened, is_triode=False, ug2=ug2)
        assert (source.srk is not None) is near

    @pytest.mark.parametrize("offset, near", [(0.0, True), (-20.0, False)])
    def test_with_the_screen_on_the_anode(self, offset: float, near: bool) -> None:
        tied = [dict(p, ug2=p["ua"], ig2=1.0) for p in make_triode_points(series_id=1)]
        source = _asked_of(points=tied, is_triode=False, ug2_track_ua=True, ug2_offset=offset)
        assert (source.srk is not None) is near


class TestWhatTheyAreComparedWith:

    def test_the_figures_of_the_stage_stay_the_computed_ones(self) -> None:
        stage = _asked_of(s=0.5 * S_AT_REST).stage
        assert stage["gm"] == pytest.approx(TUBE.s(UB, BIAS), rel=0.05)
        assert _asked_of().stage["srk_check"] == SRK_CHECK_OK

    def test_the_tag_names_what_computed_them(self) -> None:
        """A model was "numerical" as soon as S/R/K stood beside it."""
        from app.amplifier_report import _format_method_tag
        for model, tag in ((None, "amp.method_tag_numerical"), (TUBE, "amp.method_tag_model")):
            said = _format_method_tag(_asked_of(model=model).stage)
            assert said.startswith(t(tag)) and said.endswith(t("amp.method_srk_ok"))
