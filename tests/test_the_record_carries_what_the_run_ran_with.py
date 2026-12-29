"""The record of a scan carries the controls the run was made with — and
only those.

A true triode was recorded with the screen offset of the run before it
(``scan.ug2_offset = 20``, in its S/R/K zone too), a pentode with its
screen on its own supply likewise, a triode connection with a range of
screen levels it never swept; and nothing told whether the curves had
been refined or how many current samples a point was read from. Now a
screen range is recorded for a screen on its own supply, an offset for
one that follows the anode, neither for a true triode; the refinement
and the samples are recorded for every run, as they were at its start.
Records written before read as they did: the report and Compare take
each key only in the mode it belongs to. The heater of a record is the one
the tube was measured on, not the figure that stood in the field.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from app.compare_details import DetailsBox, _scan_range
from app.main_window import MainWindow
from app.report import _condition_lines
from i18n_setup import t, translator_for
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.label_formats import NO_VALUE, tracked_screen_text
from lm19.measurements import get_ug2_mode, is_ug2_track_mode
from lm19.protocol import PARAM_UH, encode_uh
from lm19.simulator.session import SimulatorSession
from tests._sim_rig import wait_for
from tests.test_scan_leaves_no_trace_of_the_last import (
    _arm,
    _finish,
    _pick_lamp,
)


pytestmark = [pytest.mark.smoke_ui, pytest.mark.timeout(40)]

OFFSET_V = 15.0
SAMPLES = 7
EN = translator_for("en")


def _points(mode: str) -> List[Dict]:
    def screen(ua: float) -> float:
        if mode == TOPOLOGY_TRIODE:
            return 0.0
        return ua + OFFSET_V if mode == TOPOLOGY_TRIODE_CONNECTED else 250.0
    return [{"ua": ua, "ug1": ug1, "ia": 5.0 + 0.05 * ua + ug1,
             "ug2": screen(ua), "ig2": 0.0 if mode == TOPOLOGY_TRIODE
             else 1.0}
            for ug1 in (-4.0, -2.0) for ua in (100.0, 150.0, 200.0)]


def _run(window: MainWindow, monkeypatch: pytest.MonkeyPatch,
         mode: str, *, refine: bool = True) -> Dict:
    """A run in ``mode`` with every screen control set to something,
    and the controls of the next run moved while it goes on; the record
    the run is saved with."""
    _pick_lamp(window, triode=mode == TOPOLOGY_TRIODE)
    _arm(window, monkeypatch)
    window.ug2_track_radio.setChecked(mode != TOPOLOGY_PENTODE)
    window.ug2_sweep_radio.setChecked(mode == TOPOLOGY_PENTODE)
    window.ug2_offset.setValue(OFFSET_V)
    window.ua_stop.setValue(250.0)          # (the screen goes that much further)
    window.refine_cb.setChecked(refine)
    window.ia_samples_spin.setValue(SAMPLES)
    window._run_scan()
    window.scan_ctrl.start_scan.assert_called_once()
    # the next run, armed meanwhile
    window.refine_cb.setChecked(not refine)
    window.ia_samples_spin.setValue(SAMPLES + 2)
    _finish(window, _points(mode))
    return window.srk.compute_from_scan.call_args.args[2]


class TestTheScreenControlsOfTheRun:

    def test_a_true_triode_carries_neither(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        meta = _run(window, monkeypatch, TOPOLOGY_TRIODE)
        scan = meta["scan"]
        assert "ug2_offset" not in scan and "ug2" not in scan
        assert scan["ug2_track_ua"] is False
        assert "ug2_offset" not in meta["_zone"]

    def test_a_screen_on_its_own_supply_carries_its_levels(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        meta = _run(window, monkeypatch, TOPOLOGY_PENTODE)
        scan = meta["scan"]
        assert "ug2_offset" not in scan
        assert scan["ug2"] == {"start": window.ug2_start.value(),
                               "stop": window.ug2_stop.value(),
                               "step": window.ug2_step.value()}
        assert scan["ug2_track_ua"] is False
        assert "ug2_offset" not in meta["_zone"]

    def test_a_screen_that_follows_the_anode_carries_its_offset(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        meta = _run(window, monkeypatch, TOPOLOGY_TRIODE_CONNECTED)
        scan = meta["scan"]
        assert scan["ug2_offset"] == OFFSET_V
        assert "ug2" not in scan
        assert scan["ug2_track_ua"] is True
        assert meta["_zone"]["ug2_offset"] == OFFSET_V


@pytest.mark.parametrize("mode", [TOPOLOGY_TRIODE, TOPOLOGY_PENTODE,
                                  TOPOLOGY_TRIODE_CONNECTED])
class TestTheRefinementAndTheSamples:

    @pytest.mark.parametrize("refine", [True, False])
    def test_as_they_were_at_the_start(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch,
            mode: str, refine: bool) -> None:
        scan = _run(window, monkeypatch, mode, refine=refine)["scan"]
        assert scan["refine"] is refine
        assert scan["ia_samples"] == SAMPLES


def _record(mode: str, **scan: Any) -> Dict:
    base = {"ua": {"start": 100, "stop": 200, "step": 50},
            "ug1": {"start": -4, "stop": -2, "step": 2},
            "uh": 6.3, "ug2_mode": mode,
            "ug2_track_ua": mode == TOPOLOGY_TRIODE_CONNECTED}
    base.update(scan)
    return {"topology": (TOPOLOGY_TRIODE if mode == TOPOLOGY_TRIODE
                         else TOPOLOGY_PENTODE), "scan": base}


_OLD = {"ug2": {"start": 200, "stop": 300, "step": 10},
        "ug2_offset": OFFSET_V}


class TestTheReadersOfTheRecord:
    """A record written before carries every key whatever the mode; the
    readers take a key only in the mode it belongs to, so the old and the
    new record of a run read the same."""

    @pytest.mark.parametrize("mode", [TOPOLOGY_TRIODE, TOPOLOGY_PENTODE,
                                      TOPOLOGY_TRIODE_CONNECTED])
    def test_the_report_reads_the_old_and_the_new_alike(
            self, mode: str) -> None:
        new = _record(mode, **(
            {"ug2": _OLD["ug2"]} if mode == TOPOLOGY_PENTODE else
            {"ug2_offset": OFFSET_V} if mode == TOPOLOGY_TRIODE_CONNECTED
            else {}))
        old = _record(mode, **_OLD)
        points = _points(mode)
        assert _condition_lines(new, mode, EN, points) == _condition_lines(
            old, mode, EN, points)

    def test_the_report_names_the_offset_of_a_triode_connection(
            self) -> None:
        lines = _condition_lines(
            _record(TOPOLOGY_TRIODE_CONNECTED, ug2_offset=OFFSET_V),
            TOPOLOGY_TRIODE_CONNECTED, EN, _points(TOPOLOGY_TRIODE_CONNECTED))
        assert any(tracked_screen_text(OFFSET_V, measured=False) in text
                   for _style, text in lines)

    @pytest.mark.parametrize("mode", [TOPOLOGY_TRIODE, TOPOLOGY_PENTODE,
                                      TOPOLOGY_TRIODE_CONNECTED])
    def test_the_mode_of_a_record_is_read_the_same(self, mode: str) -> None:
        for record in (_record(mode), _record(mode, **_OLD)):
            entry = {"data": record, "points": _points(mode)}
            assert get_ug2_mode(entry) == mode
            assert is_ug2_track_mode(entry, entry["points"]) is (
                mode == TOPOLOGY_TRIODE_CONNECTED)

    @pytest.mark.parametrize("kept, told", [
        ({"start": 0, "stop": 0, "step": 0}, NO_VALUE), ({}, NO_VALUE), (None, NO_VALUE),
        ({"start": 249.0, "stop": 249.0, "step": 0}, "249 V"), ({"start": -7.32, "stop": -5.1, "step": 0}, "-7.32..-5.1 V"),
        ({"start": 50.0, "stop": 300.0, "step": 25.0}, "50.0..300.0 / 25.0V")])
    def test_points_kept_by_hand_have_no_step(self, kept: Optional[Dict], told: str) -> None:
        """"Ua: 0..0 / 0V" of an S/R/K without a point."""
        assert _scan_range({"ua": kept}, "ua") == told

    def test_the_lines_of_the_details_are_whole_however_narrow_they_stand(self, qapp: QApplication) -> None:
        """In a window of the size it opens with the zone took four lines, and was
        given the height of one and a half."""
        box = DetailsBox()
        for width in (140, 400, 140):
            box.resize(width, 200)
            box.show()
            box.show_entry({"lamp_type": "6AC7", "lamp_id": "L1", "name": "6j4 Pentod 0-5", "points": [], "data": {
                **_record(TOPOLOGY_PENTODE), "srk": {"s": 10.59, "r": 451.11, "k": 4778.26},
                "zone": {"ua_min": 270.0, "ua_max": 300.0, "ug1_min": -2.5, "ug1_max": -1.5}}})
            QApplication.processEvents()
            assert all(value.height() >= value.heightForWidth(value.width()) > 0
                       for value in (box.ua, box.ug1, box.ug2, box.zone, box.srk))
        assert box.zone.heightForWidth(box.zone.width()) > 2 * box.lamp.height()      # (in several lines, that is)
        box.close()

    def test_compare_tells_a_triode_connection_without_a_range(
            self, window: MainWindow) -> None:
        details = window.compare_tab.details
        points = _points(TOPOLOGY_TRIODE_CONNECTED)
        on_the_anode = [dict(point, ug2=point["ua"]) for point in points]
        for record, read, told in (
                (_record(TOPOLOGY_TRIODE_CONNECTED, ug2_offset=OFFSET_V), points, ": Ua + 15 V"),
                # (the points of a record that does not say how far)
                (_record(TOPOLOGY_TRIODE_CONNECTED), points, ": Ua + 15 V"),
                (_record(TOPOLOGY_TRIODE_CONNECTED), on_the_anode, "")):
            details._show_the_screen({"data": record, "points": read}, record["scan"])
            assert details.ug2.text() == t("compare.Track_Ua") + told


def _record_of_a_scan(window: MainWindow, stores: Path, monkeypatch: pytest.MonkeyPatch) -> Dict[str, Any]:
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *_args: None))
    for name, value in (("ua_start", 100), ("ua_stop", 150), ("ua_step", 50), ("ug1_start", -12),
                        ("ug1_stop", -12), ("ug2_start", 200), ("ug2_stop", 200)):
        getattr(window, name).setValue(value)
    window.run_btn.click()
    wait_for(lambda: window._hw_busy_reason() is None and window.records.scan is not None, 25.0)
    path, = (stores / "measurements").rglob("*.json")
    return json.loads(path.read_text(encoding="utf-8"))


class TestTheHeaterInTheRecordOfAScan:
    """The field held 6.3 V; the scan had no preheat, and took the heater it
    found - or none."""

    def test_is_the_one_it_found(self, window: MainWindow, tester: SimulatorSession, stores: Path,
                                 monkeypatch: pytest.MonkeyPatch) -> None:
        tester.device.set_raw(PARAM_UH, encode_uh(5.9))
        tester.device.advance(20.0)
        monkeypatch.setattr(window, "_may_run_on_the_heater_as_it_is", lambda: True)
        assert window.uh_input.value() == pytest.approx(6.3) and not window.preheat_enabled.isChecked()
        record = _record_of_a_scan(window, stores, monkeypatch)
        assert record["scan"]["uh"] == pytest.approx(5.9, abs=0.11) and record["scan"]["ih"] == 0.0

    def test_is_none_of_a_tube_measured_cold(self, window: MainWindow, tester: SimulatorSession, stores: Path,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
        tester.device.set_raw(PARAM_UH, 0)
        tester.device.advance(60.0)
        monkeypatch.setattr(window, "_may_run_on_the_heater_as_it_is", lambda: True)
        record = _record_of_a_scan(window, stores, monkeypatch)
        assert (record["scan"]["uh"], record["scan"]["ih"]) == (0.0, 0.0)

    @pytest.mark.parametrize("tube, reads, kept", [
        ("EL84", {"uh": 6.2, "ih": 0.74}, (6.2, 0.0)), ("PCC84", {"uh": 7.1, "ih": 0.3}, (0.0, 0.3)),
        ("EL84", {"uh": 0.0, "ih": 0.0}, (0.0, 0.0))])
    def test_is_read_off_the_points_of_a_run_that_failed(
            self, window: MainWindow, tube: str, reads: Dict[str, float], kept: tuple) -> None:
        """Broken off by an error a run gives no summary, and its record said 0 V
        over points taken at 12.6."""
        window.lamp_combo.setCurrentText(tube)
        window.preheat_enabled.setChecked(False)
        window._scan_summary = None
        window.scan_ctrl.points_of_the_run = [
            {"ua": 100.0 + 50.0 * n, "ug1": -8.0, "ug2": 200.0, "ia": 10.0 + n, "ig2": 1.0, **reads} for n in range(3)]
        meta, _zone = window._meta_and_zone_of_run(window._run_ctx_for_finish())
        assert (meta["scan"]["uh"], meta["scan"]["ih"]) == pytest.approx(kept)


@pytest.mark.parametrize("preheats, uh", [(True, 6.3), (False, 0.0)])
def test_a_run_that_does_not_heat_does_not_claim_the_field(
        window: MainWindow, preheats: bool, uh: float) -> None:
    """The record of a run that failed has no summary to say what it was on."""
    window.uh_input.setValue(6.3)
    window.preheat_enabled.setChecked(preheats)
    assert window._build_scan_metadata()["scan"]["uh"] == pytest.approx(uh)
