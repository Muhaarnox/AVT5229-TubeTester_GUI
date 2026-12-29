"""The S/R/K line says what is known and stands next to the right
catalogue values.

A scan whose zone gave the transconductance but no internal resistance
wrote S into its record — the quality verdict beside the line quoted it —
while the line read "S: — R: — K: —": the figures were shown only when
all three were known. And the catalogue values in brackets were those of
the card's pentode whatever the connection: a triode-connected scan of an
EL84 stood next to S 11, R 40, K 19 of the pentode. The verdict and the
Health test take the values of the connection the data were taken in
(``quality.nominal_of``, ``LampConfig.nominal_for``); the line does the
same now — on the path that computes S/R/K from the scan and on the one
that measures them, which before had no brackets at all.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import pytest
from PySide6.QtWidgets import QTableWidget


import app.srk_widget as srk_widget
from app.srk_widget import SrkController, run_connection
from i18n_setup import t
from lm19.amplifier import SlopesAtPoint
from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.config import LampConfig, load_lamps
from lm19.constants import (
    SCREEN_ON_ANODE_TOLERANCE_V,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.label_formats import NO_VALUE
from tests._idle_workers import idle

pytestmark = pytest.mark.usefixtures("qapp")


# ── module local constants ──
S_MEASURED, R_MEASURED, K_MEASURED = 10.385, 2.191, 21.8
UA_V, UG1_V = 250.0, -8.0
# the screen of a triode connection set this far above the anode
SCREEN_ABOVE_V = 4.0 * SCREEN_ON_ANODE_TOLERANCE_V
ZONE = {"ua_min": 240.0, "ua_max": 260.0, "ug1_min": -9.0, "ug1_max": -8.6,
        "ug2": 250.0}
# readings of the scan inside the zone, as the scan path counts them
READINGS_IN_ZONE = 4


def _pentodes() -> List[LampConfig]:
    return [lamp for lamp in load_lamps() if not lamp.is_triode]


def _with_connection_values() -> LampConfig:
    """A pentode whose card gives S, R and K of the triode connection —
    each other than the pentode's."""
    for lamp in _pentodes():
        tied = lamp.triode_connected
        if (tied is not None and tied.s and tied.r and tied.k
                and (tied.s, tied.r, tied.k) != (lamp.s, lamp.r, lamp.k)):
            return lamp
    raise AssertionError("no card gives the values of a triode connection")


def _without_connection_values() -> LampConfig:
    """A pentode whose card gives the triode connection without S, R, K
    (only the current) and gives them for the pentode."""
    for lamp in _pentodes():
        tied = lamp.triode_connected
        if (tied is not None and not (tied.s or tied.r or tied.k)
                and lamp.s > 0 and lamp.r > 0 and lamp.k > 0):
            return lamp
    raise AssertionError("no card gives a triode connection without S/R/K")


def _brackets(s: Optional[float], r: Optional[float],
              k: Optional[float]) -> str:
    def one(value: Optional[float]) -> str:
        return f"{value:.1f}" if value else NO_VALUE
    return t("srk.label_srk_delta", s=one(s), r=one(r), k=one(k))


def _line(s: Optional[float], r: Optional[float],
          k: Optional[float]) -> str:
    def one(value: Optional[float]) -> str:
        return NO_VALUE if value is None else f"{value:.2f}"
    return t("srk.label_srk", s=one(s), r=one(r), k=one(k))


def _tracked_points(offset: float) -> List[Dict]:
    return [{"ua": ua, "ug1": ug1, "ug2": ua + offset, "ia": 30.0}
            for ua in (240.0, 260.0) for ug1 in (-9.0, -8.6)]


class TestEveryKnownValueIsShown:

    @pytest.mark.parametrize("s, r, k", [
        (S_MEASURED, None, None), (None, R_MEASURED, None),
        (None, None, K_MEASURED), (S_MEASURED, R_MEASURED, None),
        (S_MEASURED, R_MEASURED, K_MEASURED)])
    def test_a_known_value_by_its_figure_a_dash_for_the_rest(
            self, s: Optional[float], r: Optional[float],
            k: Optional[float]) -> None:
        assert SrkController.format_srk(s, r, k) == _line(s, r, k)

    def test_nothing_known_is_all_dashes(self) -> None:
        assert SrkController.format_srk(None, None, None) == t(
            "srk.label_srk_none")

    @pytest.mark.parametrize("s, r", [(S_MEASURED, None),
                                      (None, R_MEASURED)])
    def test_the_scan_path_shows_the_slope_it_computed(
            self, s: Optional[float], r: Optional[float],
            monkeypatch: pytest.MonkeyPatch) -> None:
        """The zone gave one slope and not the other: the line the window
        gets carries that one and the readings of the zone — the reason
        for a centre the curves do not reach is for neither slope."""
        monkeypatch.setattr(srk_widget, "slopes_at_zone_centre",
                            lambda points, zone: SlopesAtPoint(s, r, False))
        monkeypatch.setattr(srk_widget, "count_in_zone",
                            lambda points, zone: READINGS_IN_ZONE)
        ctrl = SrkController()
        lines: List[str] = []
        ctrl.label_changed.connect(lines.append)
        ctrl.compute_from_scan(_tracked_points(0.0), dict(ZONE), {},
                               is_triode=False)
        assert lines and lines[-1].startswith(_line(s, r, None))
        assert lines[-1].endswith(
            "\n" + t("srk.pt_suffix", count=READINGS_IN_ZONE))
        assert t("srk.Centre_outside_scan") not in lines[-1]


class TestTheCatalogueOfTheConnection:

    def test_a_pentode_stands_next_to_the_pentode_values(self) -> None:
        """S and R of the card; its K is the factor of the first grid to
        the screen, not the S x R on the line — no K beside it."""
        lamp = _without_connection_values()
        text = SrkController.format_srk(S_MEASURED, R_MEASURED, K_MEASURED,
                                        lamp=lamp, mode=TOPOLOGY_PENTODE)
        assert text == (_line(S_MEASURED, R_MEASURED, K_MEASURED)
                        + _brackets(lamp.s, lamp.r, None))

    def test_without_a_connection_a_pentode_card_gives_no_k(self) -> None:
        """A line written before any run knows the tube only: a pentode's
        card is that of its pentode, whose K is not the S x R shown."""
        lamp = _without_connection_values()
        text = SrkController.format_srk(S_MEASURED, R_MEASURED, K_MEASURED,
                                        lamp=lamp, mode=None)
        assert text.endswith(_brackets(lamp.s, lamp.r, None))

    def test_a_triode_card_gives_its_k(self) -> None:
        triode = next(lamp for lamp in load_lamps()
                      if lamp.is_triode and lamp.k > 0)
        for mode in (TOPOLOGY_TRIODE, None):
            text = SrkController.format_srk(
                S_MEASURED, R_MEASURED, K_MEASURED, lamp=triode, mode=mode)
            assert text.endswith(_brackets(triode.s, triode.r, triode.k))

    def test_a_triode_connection_stands_next_to_its_own(self) -> None:
        lamp = _with_connection_values()
        tied = lamp.triode_connected
        text = SrkController.format_srk(
            S_MEASURED, R_MEASURED, K_MEASURED, lamp=lamp,
            mode=TOPOLOGY_TRIODE_CONNECTED)
        assert text.endswith(_brackets(tied.s, tied.r, tied.k))
        assert _brackets(lamp.s, lamp.r, lamp.k) not in text

    def test_a_card_without_the_connection_values_gives_no_brackets(
            self) -> None:
        lamp = _without_connection_values()
        text = SrkController.format_srk(
            S_MEASURED, R_MEASURED, K_MEASURED, lamp=lamp,
            mode=TOPOLOGY_TRIODE_CONNECTED)
        assert text == _line(S_MEASURED, R_MEASURED, K_MEASURED)

    def test_a_screen_away_from_the_anode_gives_no_brackets(self) -> None:
        """The card gives the connection with the screen ON the anode."""
        lamp = _with_connection_values()
        away = SrkController.format_srk(
            S_MEASURED, R_MEASURED, K_MEASURED, lamp=lamp,
            mode=TOPOLOGY_TRIODE_CONNECTED,
            points=_tracked_points(SCREEN_ABOVE_V))
        on = SrkController.format_srk(
            S_MEASURED, R_MEASURED, K_MEASURED, lamp=lamp,
            mode=TOPOLOGY_TRIODE_CONNECTED, points=_tracked_points(0.0))
        assert away == _line(S_MEASURED, R_MEASURED, K_MEASURED)
        assert on != away

    @pytest.mark.parametrize("is_triode, track, mode", [
        (True, False, TOPOLOGY_TRIODE), (True, True, TOPOLOGY_TRIODE),
        (False, True, TOPOLOGY_TRIODE_CONNECTED),
        (False, False, TOPOLOGY_PENTODE)])
    def test_the_connection_of_a_run(self, is_triode: bool, track: bool,
                                     mode: str) -> None:
        assert run_connection(is_triode, track) == mode


# A worker that never runs.
_Worker = idle(srk_widget.SrkWorker)


def _results(points: List[Dict]) -> List[Dict]:
    return [{"s": S_MEASURED, "r": R_MEASURED, "k": K_MEASURED,
             "points": points, "uncertainty": None,
             "zone": dict(ZONE), "narrowed_by": None}]


@pytest.mark.parametrize("path", ["by hand", "after a scan", "from a scan"])
class TestBothPathsStandNextToTheSameValues:
    """The measured S/R/K — by hand and after a scan — and the S/R/K
    computed from the scan: the brackets are those of the connection of
    the run on every path."""

    @staticmethod
    def _line_of(path: str, lamp: LampConfig, track: bool,
                 monkeypatch: pytest.MonkeyPatch,
                 offset: float = 0.0) -> str:
        """The line of a run on ``path``; its points — the corners
        measured, or the scan — stand ``offset`` above the anode."""
        points = _tracked_points(offset)
        monkeypatch.setattr(srk_widget, "SrkWorker", _Worker)
        monkeypatch.setattr(srk_widget, "slopes_at_zone_centre",
                            lambda points, zone: SlopesAtPoint(
                                S_MEASURED, R_MEASURED, False))
        monkeypatch.setattr(srk_widget, "count_in_zone",
                            lambda points, zone: 4)
        ctrl = SrkController()
        lines: List[str] = []
        ctrl.label_changed.connect(lines.append)
        client = MagicMock()
        client.is_open.return_value = True
        zone = dict(ZONE, ug2_track_ua=track, is_triode=False)
        if path == "by hand":
            ctrl.measure(client, zone, AppConfig(), CalibrationData(),
                         track, offset, 1, is_triode=False, lamp=lamp)
            ctrl._on_finished(_results(points))
        elif path == "after a scan":
            ctrl.measure_after_scan(
                client, zone, AppConfig(), CalibrationData(), track, offset,
                1, pending_points=[], pending_meta={}, is_triode=False,
                lamp=lamp)
            ctrl._on_finished(_results(points))
        else:
            ctrl.compute_from_scan(points, zone, {}, lamp=lamp,
                                   is_triode=False)
        return lines[-1]

    def test_a_pentode_run_has_the_pentode_values(
            self, path: str, monkeypatch: pytest.MonkeyPatch) -> None:
        """S and R of the pentode's card, and no K: the K of the card is
        µg1g2, not the S x R the line shows."""
        lamp = _with_connection_values()
        line = self._line_of(path, lamp, False, monkeypatch)
        assert _brackets(lamp.s, lamp.r, None) in line

    def test_a_triode_connected_run_has_the_values_of_the_connection(
            self, path: str, monkeypatch: pytest.MonkeyPatch) -> None:
        lamp = _with_connection_values()
        tied = lamp.triode_connected
        line = self._line_of(path, lamp, True, monkeypatch)
        assert _brackets(tied.s, tied.r, tied.k) in line
        assert _brackets(lamp.s, lamp.r, lamp.k) not in line

    def test_a_card_without_them_gives_none(
            self, path: str, monkeypatch: pytest.MonkeyPatch) -> None:
        lamp = _without_connection_values()
        line = self._line_of(path, lamp, True, monkeypatch)
        assert "(" not in line.split("\n")[0]

    def test_a_screen_away_from_the_anode_gives_none(
            self, path: str, monkeypatch: pytest.MonkeyPatch) -> None:
        """The points of the values — the corners measured, or the scan —
        tell where the screen stood."""
        lamp = _with_connection_values()
        line = self._line_of(path, lamp, True, monkeypatch,
                             offset=SCREEN_ABOVE_V)
        assert "(" not in line.split("\n")[0]


class TestTheFallbackOfAFailedMeasurement:

    def test_stands_next_to_the_values_of_the_run(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        """S/R/K after a scan failed: it is computed from the scan, next
        to the catalogue of the tube of the run."""
        monkeypatch.setattr(srk_widget, "SrkWorker", _Worker)
        monkeypatch.setattr(srk_widget, "slopes_at_zone_centre",
                            lambda points, zone: SlopesAtPoint(
                                S_MEASURED, R_MEASURED, False))
        monkeypatch.setattr(srk_widget, "count_in_zone",
                            lambda points, zone: 4)
        monkeypatch.setattr(srk_widget.QMessageBox, "warning",
                            lambda *args, **more: None)
        lamp = _with_connection_values()
        tied = lamp.triode_connected
        ctrl = SrkController()
        lines: List[str] = []
        ctrl.label_changed.connect(lines.append)
        zone = dict(ZONE, ug2_track_ua=True, is_triode=False)
        ctrl.measure_after_scan(
            MagicMock(), zone, AppConfig(), CalibrationData(), True, 0.0, 1,
            pending_points=_tracked_points(0.0), pending_meta={"_zone": zone},
            is_triode=False, lamp=lamp)
        ctrl._on_after_scan_failed("no answer")
        assert _brackets(tied.s, tied.r, tied.k) in lines[-1]


@pytest.mark.smoke_ui
class TestTheWindowGivesTheLampAndTheConnection:
    """The places that start S/R/K and the ones that write the line
    before anything is measured give the controller the tube and the
    connection."""

    def _choose(self, window: Any, lamp: LampConfig) -> None:
        window.lamp_combo.setCurrentText(lamp.tube_type)
        window._apply_lamp(lamp.tube_type)

    def test_a_measurement_by_hand_names_the_lamp_of_the_combo(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        lamp = _with_connection_values()
        self._choose(window, lamp)
        measure = MagicMock()
        monkeypatch.setattr(window.srk, "measure", measure)
        window.conn_mgr._client = MagicMock()
        monkeypatch.setattr(window, "_hw_busy_reason", lambda **k: None)
        monkeypatch.setattr(window, "_may_run_on_the_heater_as_it_is", lambda: True)
        window._measure_srk()
        assert measure.call_args.kwargs["lamp"].tube_type == lamp.tube_type

    @pytest.mark.parametrize("tube, columns", [("EL84", 4), ("6S19P", 3)])
    def test_the_window_of_the_results_is_of_the_tube_measured(
            self, window: Any, monkeypatch: pytest.MonkeyPatch, tube: str, columns: int) -> None:
        """An EL84 measured, an ECC83 chosen since: its screen had no column,
        and nothing said whose the figures were."""
        window.lamp_combo.setCurrentText(tube)
        window.ug2_sweep_radio.setChecked(True)
        monkeypatch.setattr(window, "_hw_busy_reason", lambda **k: None)
        monkeypatch.setattr(window, "_may_run_on_the_heater_as_it_is", lambda: True)
        monkeypatch.setattr(srk_widget, "SrkWorker", _Worker)
        window.lamp_panel.lamp_id_edit.setText("A7")
        window.conn_mgr._client = MagicMock()
        window._measure_srk()
        window.srk.srk_results = [{"s": 5.0, "r": 8.0, "k": 40.0, "points": _tracked_points(0.0)}]
        window.lamp_combo.setCurrentText("ECC83" if tube == "EL84" else "EL84")
        shown: List[Any] = []
        monkeypatch.setattr(srk_widget.SrkResultsDialog, "exec", lambda dialog: shown.append(dialog))
        window.show_srk_points_btn.setEnabled(True)
        window.show_srk_points_btn.click()
        dialog, = shown
        assert tube in dialog.windowTitle() and "A7" in dialog.windowTitle()
        _figures, points = dialog.findChildren(QTableWidget)
        assert points.columnCount() == columns

    def test_a_measurement_after_a_scan_names_the_lamp_of_the_run(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        from tests.test_scan_leaves_no_trace_of_the_last import _arm
        lamp, other = _with_connection_values(), _without_connection_values()
        self._choose(window, lamp)
        _arm(window, monkeypatch)
        window._run_scan()
        self._choose(window, other)     # the next run, armed meanwhile
        window.srk_measure_separately = MagicMock()
        window.srk_measure_separately.isChecked.return_value = True
        window.srk = MagicMock()
        ctrl = MagicMock()
        ctrl.scan_start_time = None
        ctrl.scan_was_stopped = False
        window.scan_ctrl = ctrl
        window._on_scan_finished(_tracked_points(0.0))
        kwargs = window.srk.measure_after_scan.call_args.kwargs
        assert kwargs["lamp"].tube_type == lamp.tube_type

    def test_the_line_at_the_start_of_a_tied_run(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        from tests.test_scan_leaves_no_trace_of_the_last import _arm
        lamp = _with_connection_values()
        tied = lamp.triode_connected
        self._choose(window, lamp)
        _arm(window, monkeypatch)
        window.ug2_track_radio.setChecked(True)
        window._run_scan()
        window.scan_ctrl.start_scan.assert_called_once()
        assert window.srk_label.text().endswith(
            _brackets(tied.s, tied.r, tied.k))

    def test_the_tooltip_carries_the_whole_line(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """The row is narrower than the line once a verdict stands beside
        it. All three writers: the choice of a tube, the start of a scan,
        the measurement itself."""
        from tests.test_scan_leaves_no_trace_of_the_last import _arm
        lamp = _with_connection_values()
        seen = []

        def whole() -> bool:
            line, tip = window.srk_label.text(), window.srk_label.toolTip()
            seen.append(line)
            return tip.startswith(line + "\n") and tip.endswith(t("tip.SRK_line"))

        self._choose(window, lamp)
        assert whole()
        window.srk.label_changed.emit("S: 1.00\nzone narrowed")
        assert whole() and seen[-1] == "S: 1.00\nzone narrowed"
        _arm(window, monkeypatch)
        window._run_scan()
        window.scan_ctrl.start_scan.assert_called_once()
        assert whole() and seen[-1] == seen[0]

    def test_the_line_of_a_lamp_chosen_is_of_the_connection_set(
            self, window: Any) -> None:
        lamp = _with_connection_values()
        tied = lamp.triode_connected
        window.ug2_track_radio.setChecked(True)
        self._choose(window, lamp)
        assert window.srk_label.text().endswith(
            _brackets(tied.s, tied.r, tied.k))
