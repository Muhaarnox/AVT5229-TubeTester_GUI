"""Once another tube is chosen, the lamp panel and the zone are of the next run.

While a scan runs its name, the ID of its lamp and the zone of its S/R/K may
still be typed, and they are read when it ends. Another TYPE chosen meanwhile
fills the same controls with the card of that tube: an EL84 left alone gave
10.3 mA/V and "Good", the same EL84 with an EL90 chosen midway 2.8 mA/V and
"Weak" - its S/R/K was taken in the zone of the EL90 - and went to disk under
the ID typed for the EL90.

The same of what else stands beside the selector: the verdict of a scan that
was cleared off the plots, the line of an S/R/K measured on the tube before,
the points of the Manual tab.
"""
from __future__ import annotations

import datetime as dt
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Tuple
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import QDate
from PySide6.QtWidgets import QDialog, QDoubleSpinBox, QMessageBox

from app.health_record_name import default_record_name
from app.lamp_panel import DEFAULT_LAMP_ID
from app.srk_widget import MeasuredOn
from i18n_setup import t
from lm19.config import find_lamp, load_lamps
from lm19.constants import (
    SRK_METHOD_MEASURED, TOPOLOGY_PENTODE, TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED,
)

pytestmark = [pytest.mark.smoke_ui, pytest.mark.usefixtures("qapp")]

MEASURED, NEXT, THIRD = "EL84", "ECC83", "6P1P"
#: what the tube that conducts by 11 mA/V and 40 kOhm reads at its points
SLOPE, RESISTANCE = 11.0, 40.0


def test_the_tubes_of_the_cases_are_what_they_are_taken_for() -> None:
    lamps = load_lamps()
    measured, nxt = find_lamp(lamps, MEASURED), find_lamp(lamps, NEXT)
    assert not measured.is_triode and nxt.is_triode
    # (no point of the one lies in the zone of the other)
    assert abs(measured.ug1 - nxt.ug1) > 3.0


@pytest.fixture
def window(window: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    window.told: List[Tuple[str, str]] = []
    window.answer = QMessageBox.Yes
    for kind in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, kind, staticmethod(
            lambda _parent, _title, text, *_more, kind=kind: window.told.append((kind, text))))

    def question(_parent: Any, _title: str, text: str, *_more: Any) -> Any:
        window.told.append(("question", text))
        return window.answer

    monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
    yield window
    window.conn_mgr._client = None


def _choose(window: Any, tube: str) -> None:
    window.lamp_combo.setCurrentIndex(window.lamp_combo.findText(tube))
    assert window.lamp_combo.currentText() == tube


def _name(window: Any, lamp_id: str, name: str, made: int) -> None:
    panel = window.lamp_panel
    panel.lamp_id_edit.setText(lamp_id)
    window.measurement_name_edit.setText(name)
    panel.mfg_date_cb.setChecked(True)
    panel.mfg_date_edit.setDate(QDate(made, 3, 1))


def _start(window: Any, tube: str = MEASURED) -> None:
    """A run started the way the button starts it, without an instrument."""
    _choose(window, tube)
    _name(window, "A1", "first", 1975)
    client = MagicMock()
    client.is_open.return_value = True
    window.conn_mgr._client = client
    window.preheat_enabled.setChecked(True)
    window.scan_ctrl.start_scan = MagicMock()
    window._run_scan()
    assert window.scan_ctrl.start_scan.call_count == 1
    window.scan_ctrl.scan_in_progress = True


def _points(lamp: Any) -> List[Dict]:
    """The curves of a tube around the point of its card."""
    return [{"ua": float(ua), "ug1": lamp.ug1 + step, "ug2": lamp.ug2, "ig2": 5.0,
             "ia": lamp.ia + SLOPE * step + (ua - lamp.ua) / RESISTANCE,
             "uh": 6.3, "ih": 0.76}
            for step in (-1.0, -0.5, 0.0, 0.5, 1.0)
            for ua in range(int(lamp.ua) - 60, int(lamp.ua) + 41, 20)]


def _finish(window: Any, monkeypatch: pytest.MonkeyPatch, failed: bool = False) -> Dict:
    """The run ends; the record that goes to disk is returned."""
    saved: List[Dict] = []
    monkeypatch.setattr("app.main_window_scan.save_measurement",
                        lambda _tube, _lamp_id, record: saved.append(record) or Path("kept.json"))
    window.srk_measure_separately.setChecked(False)
    window.scan_ctrl.reset_outputs = MagicMock(return_value=None)
    window._scan_summary = None
    points = _points(find_lamp(window.lamps, MEASURED))
    window.scan_ctrl.scan_in_progress = False
    if failed:
        window.scan_ctrl.points_of_the_run = [dict(point, series_id=0) for point in points]
        window._on_scan_failed("the port is gone")
    else:
        window._on_scan_finished(points)
    assert len(saved) == 1
    return saved[0]


def _labels(record: Dict) -> Tuple:
    return tuple(record.get(key) for key in ("tube_type", "lamp_id", "name", "mfg_date"))


OF_THE_RUN = (MEASURED, "A1", "first", "1975-03")


class TestAScanKeepsWhatWasSaidOfItsTube:

    @pytest.mark.parametrize("failed", [False, True])
    def test_when_another_tube_is_chosen_while_it_runs(
            self, window: Any, monkeypatch: pytest.MonkeyPatch, failed: bool) -> None:
        _start(window)
        zone = window._zone_dict()
        _choose(window, NEXT)
        _name(window, "C3", "third", 1999)
        record = _finish(window, monkeypatch, failed)
        assert _labels(record) == OF_THE_RUN
        assert {key: record["zone"][key] for key in ("ua_min", "ua_max", "ug1_min", "ug1_max")} == {
            key: zone[key] for key in ("ua_min", "ua_max", "ug1_min", "ug1_max")}
        # ... and the figures are those of the tube, not of that corner of it
        assert record["srk"]["s"] == pytest.approx(SLOPE, rel=0.02)
        assert record["srk"]["r"] == pytest.approx(RESISTANCE, rel=0.05)

    def test_the_tester_is_sent_to_the_corners_of_its_own_zone(self, window: Any) -> None:
        """S/R/K measured after the scan: the EL84 is still in the socket, and
        the zone of an ECC83 stands at a grid 5 V more open."""
        _start(window)
        zone, context = window._zone_dict(), window._scan_run_ctx
        _choose(window, NEXT)
        _name(window, "C3", "third", 1999)
        window.srk_measure_separately.setChecked(True)
        window.conn_mgr = MagicMock(is_connected=True)
        window.srk.measure_after_scan = MagicMock()
        window.scan_ctrl.scan_in_progress = False
        window._on_scan_finished(_points(find_lamp(window.lamps, MEASURED)))
        (_client, sent, *_more), given = window.srk.measure_after_scan.call_args
        bounds = ("ua_min", "ua_max", "ug1_min", "ug1_max", "ug2")
        assert {key: sent[key] for key in bounds} == {key: zone[key] for key in bounds}
        assert given["lamp"].tube_type == MEASURED and given["limits"] == context.limits
        assert window.records.srk_measured_on[:2] == (MEASURED, "A1")

    def test_through_several_tubes(self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """What stood when its own tube was left counts, not what was typed
        for the one after."""
        _start(window)
        _choose(window, NEXT)
        _name(window, "C3", "third", 1999)
        _choose(window, THIRD)
        _name(window, "P5", "fifth", 1961)
        assert _labels(_finish(window, monkeypatch)) == OF_THE_RUN

    def test_the_zone_tuned_while_it_ran_is_kept(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        _start(window)
        window.zone_ua_min.setValue(window.zone_ua_min.value() - 30.0)
        tuned = window._zone_dict()
        _choose(window, NEXT)
        record = _finish(window, monkeypatch)
        assert record["_zone"]["ua_min"] == tuned["ua_min"]
        assert record["_zone"]["ug1_min"] == tuned["ug1_min"]

    def test_back_on_its_tube_the_scan_keeps_what_was_said_of_it(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """The ID typed for the tube looked at meanwhile went into its file,
        and its S/R/K was taken in the zone of the card."""
        _start(window)
        window.zone_ua_min.setValue(150.0)
        window.zone_ua_max.setValue(200.0)
        _choose(window, NEXT)
        _name(window, "C3", "third", 1999)
        _choose(window, MEASURED)
        assert window.records.lamp_of_the_scan() == ("A1", "1975-03")
        record = _finish(window, monkeypatch)
        assert _labels(record) == OF_THE_RUN
        assert (record["zone"]["ua_min"], record["zone"]["ua_max"]) == (150.0, 200.0)

    def test_the_panel_is_never_written_into(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """Given back the ID of the scan, it filed the next lamp under it. (The
        date is of the C3 of one type: a C3 of another has none.)"""
        panel = window.lamp_panel

        def stands() -> Tuple:
            return panel.lamp_id(), window.measurement_name_edit.text(), panel.mfg_date()

        def typed(tube: str) -> Tuple:
            return "C3", "third", "1999-03" if tube == NEXT else ""

        _start(window)
        _choose(window, NEXT)
        _name(window, "C3", "third", 1999)
        for tube in (MEASURED, NEXT, MEASURED, THIRD, NEXT):
            _choose(window, tube)
            assert stands() == typed(tube), tube
        assert _labels(_finish(window, monkeypatch)) == OF_THE_RUN
        for tube in (MEASURED, NEXT):
            _choose(window, tube)
            assert stands() == typed(tube), tube
        window.scan_ctrl.start_scan.reset_mock()
        window._run_scan()
        assert window.scan_ctrl.start_scan.call_count == 1
        assert window.records.lamp_of_the_scan() == ("C3", "1999-03")

    def test_the_id_of_the_next_lamp_of_its_type_is_not_its_own(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """Typed while another tube stood there, then its type was chosen."""
        _start(window)
        _choose(window, NEXT)
        _name(window, "B7", "seventh", 1988)
        _choose(window, MEASURED)
        assert _labels(_finish(window, monkeypatch)) == OF_THE_RUN
        assert window.lamp_panel.lamp_id() == "B7"

    @pytest.mark.parametrize("change, labels", [
        (dict(lamp_id="A7"), (MEASURED, "A7", "first", None)),      # another lamp, its date unknown
        (dict(name="renamed"), (MEASURED, "A1", "renamed", "1975-03")),
        # the date alone put right: the "C3" beside it was typed for the other tube
        (dict(made=1980), (MEASURED, "A1", "first", "1980-03")),
        # its own ID typed back brings its date, and that is taken off
        (dict(lamp_id="A1"), OF_THE_RUN),
        (dict(lamp_id="A1", made=None), (MEASURED, "A1", "first", None)),
    ])
    def test_back_on_its_tube_what_the_user_changes_counts(
            self, window: Any, monkeypatch: pytest.MonkeyPatch, change: Dict,
            labels: Tuple) -> None:
        _start(window)
        _choose(window, NEXT)
        _name(window, "C3", "third", 1999)
        _choose(window, MEASURED)
        if "lamp_id" in change:
            window.lamp_panel.lamp_id_edit.setText(change["lamp_id"])
        if "name" in change:
            window.measurement_name_edit.setText(change["name"])
        if change.get("made"):
            window.lamp_panel.mfg_date_cb.setChecked(True)
            window.lamp_panel.mfg_date_edit.setDate(QDate(change["made"], 3, 1))
        elif "made" in change:
            window.lamp_panel.mfg_date_cb.setChecked(False)
        assert _labels(_finish(window, monkeypatch)) == labels

    def test_what_is_typed_on_the_second_look_away_is_not_its_own(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        _start(window)
        _choose(window, NEXT)
        _name(window, "C3", "third", 1999)
        _choose(window, MEASURED)
        _choose(window, NEXT)
        _name(window, "D4", "fourth", 2001)
        assert _labels(_finish(window, monkeypatch)) == OF_THE_RUN

    @pytest.mark.parametrize("first_of_the_list", [False, True])
    def test_the_cards_read_anew_leave_what_the_user_changed(
            self, window: Any, monkeypatch: pytest.MonkeyPatch,
            first_of_the_list: bool) -> None:
        """"Reload config" in the middle of the run: the tube stays on the
        panel, wherever in the list it stands."""
        tube = window.lamps[0].tube_type if first_of_the_list else MEASURED
        _start(window, tube)
        window.zone_ua_min.setValue(150.0)
        window.zone_ua_max.setValue(200.0)
        _choose(window, NEXT)
        _name(window, "C3", "third", 1999)
        _choose(window, tube)
        window.lamp_panel.lamp_id_edit.setText("A7")
        window._load_lamps()
        assert window.lamp_combo.currentText() == tube
        record = _finish(window, monkeypatch)
        assert record["lamp_id"] == "A7"
        assert (record["zone"]["ua_min"], record["zone"]["ua_max"]) == (150.0, 200.0)

    def test_each_bound_of_the_zone_is_watched(self, window: Any) -> None:
        _start(window)
        _choose(window, NEXT)
        _choose(window, MEASURED)
        bounds = {name.removeprefix("zone_"): field for name, field in vars(window).items()
                  if name.startswith("zone_") and isinstance(field, QDoubleSpinBox)}
        assert len(bounds) == 5
        for bound, field in bounds.items():
            before = field.value()
            # (not past the other end: they are put in their order)
            field.setValue(before - 0.1)
            assert field.value() != before
            assert window.run_labels.of_the_run()["_zone"][bound] == field.value(), bound
            field.setValue(before)

    def test_the_date_typed_with_another_id_counts(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """Made in the month of the lamp whose date stood there: the field
        reads as it did, and the date of the scan's own lamp went with it."""
        _start(window)
        _choose(window, NEXT)
        _name(window, "C3", "third", 1999)
        _choose(window, MEASURED)
        _name(window, "A7", "first", 1999)
        assert _labels(_finish(window, monkeypatch)) == (MEASURED, "A7", "first", "1999-03")

    def test_a_change_made_there_is_kept_when_it_is_left_again(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        _start(window)
        _choose(window, NEXT)
        _name(window, "C3", "third", 1999)
        _choose(window, MEASURED)
        _name(window, "A7", "renamed", 1980)
        _choose(window, NEXT)
        _name(window, "C4", "fourth", 2001)
        _choose(window, MEASURED)
        assert _labels(_finish(window, monkeypatch)) == (MEASURED, "A7", "renamed", "1980-03")

    def test_the_zone_counts_whole(self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """Half of the zone kept and half of the one typed may be no zone."""
        _start(window)
        window.zone_ua_min.setValue(150.0)
        window.zone_ua_max.setValue(200.0)
        _choose(window, NEXT)
        _choose(window, MEASURED)
        window.zone_ua_min.setValue(230.0)
        record = _finish(window, monkeypatch)
        assert (record["zone"]["ua_min"], record["zone"]["ua_max"]) == (
            230.0, window.zone_ua_max.value())
        assert record["zone"]["ua_max"] > 230.0

    def test_the_connection_armed_next_is_no_change_of_the_zone(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        _start(window)
        window.zone_ua_min.setValue(150.0)
        window.zone_ua_max.setValue(200.0)
        _choose(window, NEXT)
        _choose(window, MEASURED)
        window.ug2_track_radio.setChecked(True)
        window.ug2_offset.setValue(5.0)
        assert _finish(window, monkeypatch)["zone"]["ua_max"] == 200.0

    def test_what_was_kept_for_a_scan_is_not_the_next_ones(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        _start(window)
        _choose(window, NEXT)
        _finish(window, monkeypatch)
        _start(window)
        _name(window, "B7", "seventh", 1988)
        assert _labels(_finish(window, monkeypatch)) == (MEASURED, "B7", "seventh", "1988-03")

    def test_a_tube_left_without_a_scan_is_kept_for_none(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """The scan before was of it."""
        _start(window)
        _finish(window, monkeypatch)
        _choose(window, NEXT)
        assert window.run_labels._left_with is None

    def test_after_clear_nothing_stands_for_a_scan(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        _start(window)
        _choose(window, NEXT)
        _finish(window, monkeypatch)
        window.plot_mgr.clear_all()
        window._forget_the_scan_cleared()
        window.lamp_panel.lamp_id_edit.setText("C3")
        assert window.records.lamp_of_the_scan()[0] == "C3"

    def test_a_date_taken_off_before_the_change_is_no_date(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        _start(window)
        window.lamp_panel.mfg_date_cb.setChecked(False)
        _choose(window, NEXT)
        _name(window, "C3", "third", 1999)
        assert "mfg_date" not in _finish(window, monkeypatch)

    def test_a_record_without_a_snapshot_is_named_too(self, window: Any) -> None:
        window.measurement_name_edit.setText("")
        window.run_labels.record = None
        assert window.run_labels.record_for_the_file()["name"] == "scan"

    def test_a_run_nobody_named_is_a_scan(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        _start(window)
        window.measurement_name_edit.setText("")
        _choose(window, NEXT)
        _name(window, "C3", "third", 1999)
        assert _finish(window, monkeypatch)["name"] == "scan"

    def test_the_time_is_that_of_the_end(self, window: Any,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
        """The record is dated when the run ends, not when it began."""
        clock = {"now": dt.datetime(2026, 3, 1, 10, 0, 0)}
        monkeypatch.setattr("app.main_window_settings.dt", SimpleNamespace(
            datetime=SimpleNamespace(now=lambda: clock["now"])))
        _start(window)
        _choose(window, NEXT)
        clock["now"] = dt.datetime(2026, 3, 1, 10, 47, 12)
        assert _finish(window, monkeypatch)["timestamp"] == "2026-03-01T10:47:12"

    def test_a_document_made_while_it_runs_is_of_its_lamp(self, window: Any) -> None:
        _start(window)
        assert window.records.lamp_of_the_scan() == ("A1", "1975-03")
        _choose(window, NEXT)
        _name(window, "C3", "third", 1999)
        assert window.records.lamp_of_the_scan() == ("A1", "1975-03")
        window.plot_mgr.points = [dict(point, series_id=0) for point
                                  in _points(find_lamp(window.lamps, MEASURED))]
        entry = window.exports._csv_entry(0, window.plot_mgr.points)
        assert (entry["lamp_type"], entry["lamp_id"], entry["name"],
                entry["mfg_date"]) == OF_THE_RUN

    def test_a_tube_never_left_goes_by_the_panel(self, window: Any) -> None:
        """A scan of before the program knew the panel (nothing was said)."""
        _choose(window, NEXT)
        _name(window, "C3", "third", 1999)
        assert window.run_labels.of_tube("6SN7")["lamp_id"] == "C3"


class TestAScanClearedOffThePlots:

    @staticmethod
    def _clear(window: Any, monkeypatch: pytest.MonkeyPatch, everything: bool) -> None:
        import app.clear_dialog as clear_dialog

        monkeypatch.setattr(clear_dialog.ClearSeriesDialog, "exec",
                            lambda _self: QDialog.DialogCode.Accepted)
        monkeypatch.setattr(clear_dialog.ClearSeriesDialog, "is_remove_all",
                            property(lambda _self: everything))
        monkeypatch.setattr(clear_dialog.ClearSeriesDialog, "selected_series_ids",
                            property(lambda _self: [0]))
        window._clear_all_plots()

    @pytest.mark.parametrize("everything", [True, False])
    def test_takes_its_verdict_along(self, window: Any, monkeypatch: pytest.MonkeyPatch,
                                     everything: bool) -> None:
        _start(window)
        _finish(window, monkeypatch)
        assert window.quality_label.text() != ""
        self._clear(window, monkeypatch, everything)
        assert window.quality_label.text() == "" and window.records.record_of(0) is None
        _choose(window, NEXT)
        _choose(window, MEASURED)                   # another lamp of the type
        assert window.quality_label.text() == ""

    @pytest.mark.parametrize("later", [False, True])
    def test_takes_its_s_r_k_along(self, window: Any, monkeypatch: pytest.MonkeyPatch,
                                   later: bool) -> None:
        """S 10.30 stood beside empty plots. One measured by its button since
        is not of the scan."""
        _start(window)
        _finish(window, monkeypatch)
        line = window.srk_label.text()
        assert f"{SLOPE:.2f}" in line
        if later:
            window.srk.srk_results = [{"s": 9.5, "r": 40.0, "k": 380.0}]
            window.srk.label_changed.emit("S: 9.50 by the button")
        self._clear(window, monkeypatch, everything=True)
        assert f"{SLOPE:.2f}" not in window.srk_label.text()
        _choose(window, NEXT)
        _choose(window, MEASURED)
        assert f"{SLOPE:.2f}" not in window.srk_label.text()
        assert ("by the button" in window.srk_label.text()) is later
        assert bool(window.srk.srk_results) is later

    def test_an_overlay_taken_off_leaves_it(self, window: Any,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
        import app.clear_dialog as clear_dialog

        _start(window)
        record = _finish(window, monkeypatch)
        window.plot_mgr.points.append({"ua": 1.0, "ug1": 0.0, "ia": 1.0, "series_id": 4})
        monkeypatch.setattr(clear_dialog.ClearSeriesDialog, "exec",
                            lambda _self: QDialog.DialogCode.Accepted)
        monkeypatch.setattr(clear_dialog.ClearSeriesDialog, "is_remove_all",
                            property(lambda _self: False))
        monkeypatch.setattr(clear_dialog.ClearSeriesDialog, "selected_series_ids",
                            property(lambda _self: [4]))
        window._clear_all_plots()
        assert window.quality_label.text() != ""
        assert window.records.record_of(0)["timestamp"] == record["timestamp"]

    def test_while_its_s_r_k_is_measured_takes_its_verdict_along(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """The record comes when the measurement ends, and the plots are empty."""
        _start(window)
        record = _finish(window, monkeypatch)
        self._clear(window, monkeypatch, everything=True)
        saved: List[Dict] = []
        monkeypatch.setattr("app.main_window_scan.save_measurement",
                            lambda _tube, _lamp_id, measured: saved.append(measured) or Path("kept.json"))
        window._on_scan_measurement(dict(record), record["points"])
        assert len(saved) == 1                              # it is kept on disk
        assert window.quality_label.text() == "" and window.records.record_of(0) is None

    @pytest.mark.parametrize("failed", [False, True])
    def test_one_cleared_while_it_ran_still_knows_its_tube(
            self, window: Any, monkeypatch: pytest.MonkeyPatch, failed: bool) -> None:
        """Its points come back whole at the end; the plots had forgotten
        what they are of, and it went by the selector."""
        _start(window)
        window.plot_mgr.points = [{"ua": 100.0, "ug1": -8.0, "ug2": 250.0, "ia": 9.0,
                                   "series_id": 0}]
        self._clear(window, monkeypatch, everything=True)
        assert window.plot_mgr.scan_tube_type == ""
        _choose(window, NEXT)
        record = _finish(window, monkeypatch, failed)
        assert window.plot_mgr.series_tube_type(0) == MEASURED
        assert window.plot_mgr.series_topology(0) == TOPOLOGY_PENTODE
        # ... and they are on the plots again, all that is in the record
        assert len(window.plot_mgr.scan_points()) == len(record["points"]) > 1

    @pytest.mark.parametrize("tube, tied, mode, follows", [
        (MEASURED, False, TOPOLOGY_PENTODE, False),
        (MEASURED, True, TOPOLOGY_TRIODE_CONNECTED, True),
        (NEXT, False, TOPOLOGY_TRIODE, True)])
    def test_the_stamp_is_the_same_at_both_ends(
            self, window: Any, tube: str, tied: bool, mode: str, follows: bool) -> None:
        _choose(window, tube)
        window.ug2_track_radio.setChecked(tied)
        _start(window, tube)
        plots = window.plot_mgr

        def stamp() -> Tuple:
            return plots.scan_tube_type, plots.scan_mode, plots.series_ug2_track.get(0)

        at_the_start = stamp()
        assert at_the_start == (tube, mode, follows)
        plots.clear_all()
        assert stamp() == ("", "", None)
        window._stamp_the_finished_scan(window.run_labels.record, window._scan_run_ctx)
        assert stamp() == at_the_start


class TestTheHealthTabAfterAScan:
    """A tube is scanned, then tested: its type, its ID and its date were typed a
    second time there, and its section chosen again."""

    SECTION = 2

    def _scanned(self, window: Any, monkeypatch: pytest.MonkeyPatch, failed: bool = False) -> None:
        _choose(window, NEXT)
        window.anode_group.button(self.SECTION).setChecked(True)
        _start(window, NEXT)
        _finish(window, monkeypatch, failed)

    @staticmethod
    def _says(window: Any) -> Tuple:
        panel = window.health_tab.lamp_panel
        return panel.tube_type(), panel.typed_id(), panel.anode(), panel.mfg_date()

    @pytest.mark.parametrize("failed", [False, True])
    def test_takes_its_lamp_at_a_click(self, window: Any, monkeypatch: pytest.MonkeyPatch, failed: bool) -> None:
        """Whatever stands on the panel of the Measure tab by then, with its
        curves or without them."""
        tab = window.health_tab
        assert tab.lamp_panel.isAncestorOf(tab.from_scan_btn) and not tab.from_scan_btn.isEnabled()
        self._scanned(window, monkeypatch, failed)
        _choose(window, THIRD)
        _name(window, "P5", "fifth", 1961)
        TestAScanClearedOffThePlots._clear(window, monkeypatch, everything=True)
        tab.tube_combo.setCurrentText(MEASURED)
        tab.lamp_id_edit.setText("E9")
        assert self._says(window) == (MEASURED, "E9", 1, "")
        tab.from_scan_btn.click()
        assert self._says(window) == (NEXT, "A1", self.SECTION, "1975-03")
        assert tab.name_edit.text() == default_record_name(NEXT, "A1")

    def test_looks_at_the_baseline_of_its_section(self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """... also when the section is all that changes there."""
        self._scanned(window, monkeypatch)
        tab, looked = window.health_tab, []
        tab.tube_combo.setCurrentText(NEXT)
        tab.lamp_id_edit.setText("A1")
        assert tab.lamp_panel.anode() != self.SECTION
        monkeypatch.setattr(tab.references, "look_at_the_baseline",
                            lambda *lamp: looked.append((*lamp, tab.lamp_panel.anode())))
        tab.from_scan_btn.click()
        assert looked == [(NEXT, "A1", self.SECTION)]

    def test_is_not_offered_a_tube_it_has_no_card_of(self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """Its ID would have gone to the tube chosen there."""
        self._scanned(window, monkeypatch)
        assert window.health_tab.from_scan_btn.isEnabled()
        window.lamps = [lamp for lamp in window.lamps if lamp.tube_type != NEXT]
        window.health_tab.refresh_lamps()
        assert not window.health_tab.from_scan_btn.isEnabled()


class TestTheLineOfSRKOfAnotherTube:

    @staticmethod
    def _measure(window: Any, tube: str) -> None:
        """As the button does it, the run itself left out."""
        _choose(window, tube)
        window.conn_mgr._client = MagicMock()
        window.scan_ctrl.reset_outputs = MagicMock(return_value=None)
        window._may_run_on_the_heater_as_it_is = lambda: True
        worker = MagicMock()
        window.srk._release_worker = lambda: True
        with pytest.MonkeyPatch.context() as patched:
            patched.setattr("app.srk_widget.SrkWorker", lambda *a, **k: worker)
            window._measure_srk()

    RESULT = {"s": 10.14, "r": 48.05, "k": 487.1, "points": []}

    def test_names_the_tube_it_was_measured_on(self, window: Any) -> None:
        self._measure(window, MEASURED)
        assert window.srk_label.text() == t("srk.Measuring")
        _choose(window, NEXT)
        window.srk._on_progress(1, 3)
        assert window.srk_label.text() == f"{MEASURED}: {t('srk.Measuring_progress', done=1, total=3)}"
        window.srk._on_finished([self.RESULT])
        line = window.srk_label.text()
        assert line.startswith(f"{MEASURED}: ") and "10.14" in line
        assert window.srk_label.toolTip().startswith(line)
        _choose(window, MEASURED)                           # its own again: no name is needed
        assert window.srk_label.text() == line.removeprefix(f"{MEASURED}: ")

    def test_comes_back_with_its_tube(self, window: Any) -> None:
        """"Choose EL84 and save again": the line of the EL84 showed dashes,
        and the record got the figures."""
        self._measure(window, MEASURED)
        window.srk._on_finished([self.RESULT])
        own = window.srk_label.text()
        _choose(window, NEXT)
        assert "10.14" not in window.srk_label.text()
        assert window.srk_label.text() == window.srk.format_srk(
            None, None, None, lamp=find_lamp(window.lamps, NEXT), mode=TOPOLOGY_TRIODE)
        _choose(window, MEASURED)
        assert window.srk_label.text() == own and "10.14" in own

    def test_goes_with_the_next_scan(self, window: Any) -> None:
        self._measure(window, MEASURED)
        window.srk._on_finished([self.RESULT])
        window.srk.worker = None                            # its thread is over
        _start(window)
        _choose(window, NEXT)
        _choose(window, MEASURED)
        assert "10.14" not in window.srk_label.text()

    def test_no_figure_stands_behind_a_line_that_shows_none(self, window: Any) -> None:
        """S/R/K of one lamp, a scan of another, and Save wrote the first
        one's figures for a third: the line showed dashes."""
        self._measure(window, MEASURED)
        window.srk._on_finished([self.RESULT])
        window.srk.worker = None
        assert window.by_hand._lamp_of_the_srk()[0] == MEASURED
        _start(window, NEXT)
        assert window.srk.srk_results == [] and not window.show_srk_points_btn.isEnabled()
        _choose(window, MEASURED)
        assert "10.14" not in window.srk_label.text()
        assert window.by_hand._lamp_of_the_srk() is None

    def test_is_plain_under_its_own_tube(self, window: Any) -> None:
        self._measure(window, MEASURED)
        window.srk._on_finished([self.RESULT])
        assert "10.14" in window.srk_label.text() and MEASURED not in window.srk_label.text()

def test_a_record_without_points_takes_no_verdict_away(
        window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """S/R/K saved by hand wiped the verdict of the scan on the plots."""
    _start(window)
    record = _finish(window, monkeypatch)
    verdict = window.quality_label.text()
    assert verdict != ""
    window._save_and_display_measurement(dict(record, points=[]), [])
    assert window.quality_label.text() == verdict


class TestARecordMadeByHand:
    """Save of the S/R/K zone and of the Manual tab: each thing goes to disk
    under the tube it was measured on, with the ID that stood for it."""

    POINT = {"ua": 250.0, "ug1": -7.3, "ug2": 250.0, "ia": 48.0, "ig2": 5.0,
             "uh": 6.3, "ih": 0.76}
    ZONE = {"ua_min": 230.0, "ua_max": 250.0, "ug1_min": -7.5, "ug1_max": -7.1}

    @pytest.fixture
    def hand(self, window: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
        """The window with the records it saves, the questions it asks and the
        answer it gets."""
        window.saved = []
        window.asked = []
        monkeypatch.setattr(window.by_hand, "_save",
                            lambda record, points: window.saved.append(record) or True)
        def ask(measured: Any, now: Tuple[str, str], what: str) -> Any:
            window.asked.append((measured, now, what))
            return window.under

        window.under = None
        monkeypatch.setattr(window.by_hand, "_ask_under_which_lamp", ask)
        return window

    HOW_SURE = {"s_rel": 0.03, "r_rel": 0.05, "k_rel": 0.06}

    def _srk_of(self, window: Any, tube: str, lamp_id: str = "A1") -> None:
        """S/R/K measured by its button on *tube*."""
        _choose(window, tube)
        _name(window, lamp_id, "first", 1975)
        window.records.srk_measured_on = MeasuredOn(tube, lamp_id, 1, "first")
        window.srk.srk_results = [{"s": 10.0, "r": 40.0, "k": 400.0, "uncertainty": dict(self.HOW_SURE)}]
        window.srk.srk_points = [{"ua": 250.0}]
        window.srk.results_zone = dict(self.ZONE)
        window.srk._mode_of_run = TOPOLOGY_TRIODE_CONNECTED

    def _points_of(self, window: Any, *lamps: Tuple[str, str]) -> List[Dict]:
        """Points taken on the Manual tab, each with the lamp then named."""
        tab = window.manual_tab
        tab._clear_points()
        for tube, lamp_id in lamps:
            _choose(window, tube)
            window.lamp_panel.lamp_id_edit.setText(lamp_id)
            tab.get_client = lambda: MagicMock(get_param=MagicMock(return_value=1))     # its first anode
            with pytest.MonkeyPatch.context() as patched:
                patched.setattr("app.manual_tab.everything_read", lambda *_asked: {
                    **self.POINT, "ia_range": 1, "er": 0})
                tab._take_point()
        assert len(tab.manual_points) == len(lamps)
        return list(tab.manual_points)

    @staticmethod
    def _is(record: Dict) -> Tuple:
        return (record["tube_type"], record["lamp_id"], len(record["points"]),
                record["srk"]["s"])

    def test_nothing_makes_no_empty_record(self, hand: Any) -> None:
        """S/R/K computed from a scan is in the file of the scan: Save wrote
        "Measurement saved (0 points)" and a file with nothing in it."""
        hand.srk.srk_results = []
        hand.by_hand.save([])
        hand.srk.srk_results = [{"s": None, "r": None, "k": None}]
        hand.by_hand.save([])
        assert hand.saved == [] and hand.asked == []
        assert hand.told == [("information", t("msg.Nothing_measured_by_hand"))] * 2

    @pytest.mark.parametrize("with_the_points", [True, False])
    def test_the_button_saves_it_with_the_points_where_the_tab_says_so(
            self, hand: Any, with_the_points: bool) -> None:
        self._srk_of(hand, MEASURED)
        self._points_of(hand, (MEASURED, "A1"))
        hand.manual_tab.include_points_cb.setChecked(with_the_points)
        hand.save_manual_btn.click()
        assert 10.0 in [record["srk"]["s"] for record in hand.saved]
        assert sum(len(record["points"]) for record in hand.saved) == int(with_the_points)

    def test_its_own_is_saved_as_it_was_measured(self, hand: Any) -> None:
        self._srk_of(hand, MEASURED)
        hand.by_hand.save([])
        record, = hand.saved
        assert self._is(record) == (MEASURED, "A1", 0, 10.0)
        assert record["srk_points"] == [{"ua": 250.0}] and record["name"] == "first"
        assert record["srk_method"] == SRK_METHOD_MEASURED
        # (a report shows how sure the figures are, whoever saved them)
        assert record["srk"] == {"s": 10.0, "r": 40.0, "k": 400.0, "uncertainty": self.HOW_SURE}
        assert record["srk_results"] == [record["srk"]]
        # the zone and the connection it was measured in, not those armed next
        assert record["zone"] == self.ZONE
        assert record["scan"]["ug2_mode"] == TOPOLOGY_TRIODE_CONNECTED
        assert record["scan"]["ug2_track_ua"] is True and record["topology"] == TOPOLOGY_PENTODE
        assert hand.asked == []
        assert hand.told == [("information", t("msg.Saved_srk"))]

    def test_an_id_typed_afterwards_is_asked_about(self, hand: Any) -> None:
        """Of the first lamp too: the ID the panel begins with, "L1", is also
        one that lamps have, and the next of them got its figures."""
        points = self._points_of(hand, (MEASURED, DEFAULT_LAMP_ID))
        self._srk_of(hand, MEASURED, DEFAULT_LAMP_ID)
        hand.lamp_panel.lamp_id_edit.setText("L2")
        hand.by_hand.save(points)
        (measured, now, what), = hand.asked
        assert (measured, now) == ({(MEASURED, DEFAULT_LAMP_ID)}, (MEASURED, "L2"))
        assert what.startswith("S/R/K, ")                   # the points as well

    def test_a_measurement_refused_leaves_them_of_their_lamp(
            self, hand: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """"Connect first", with the ID of the next lamp typed already: the
        figures that stand became those of the next one."""
        self._srk_of(hand, MEASURED)
        _name(hand, "B2", "second", 1962)
        monkeypatch.setattr(hand, "_may_run_on_the_heater_as_it_is", lambda: True)
        hand._measure_srk()
        assert hand.told == [("warning", t("msg.Connect_first"))]
        hand.by_hand.save([])
        assert hand.asked == [({(MEASURED, "A1")}, (MEASURED, "B2"), "S/R/K")]

    @pytest.mark.parametrize("lamp_id", ["B2", ""], ids=["with an ID", "without one"])
    def test_one_that_begins_is_of_the_lamp_on_the_panel(
            self, hand: Any, monkeypatch: pytest.MonkeyPatch, lamp_id: str) -> None:
        self._srk_of(hand, MEASURED)
        _name(hand, lamp_id, "second", 1962)
        monkeypatch.setattr(hand, "_may_run_on_the_heater_as_it_is", lambda: True)
        monkeypatch.setattr("app.srk_widget.SrkWorker", MagicMock())
        hand.conn_mgr._client = MagicMock()
        hand.conn_mgr._client.is_open.return_value = True
        hand._measure_srk()
        hand.srk.worker.start.assert_called_once_with()
        hand.srk.worker = None
        assert hand.records.srk_measured_on == (
            MEASURED, lamp_id, hand.lamp_panel.anode(), "second")

    def test_one_named_after_it_was_measured_goes_under_its_name(self, hand: Any) -> None:
        """The figures have come, and the ID is typed: it is of the lamp that
        stands there still."""
        points = self._points_of(hand, (MEASURED, ""))
        self._srk_of(hand, MEASURED, "")
        hand.srk.label_changed.emit("S 10.0")
        assert "S 10.0" in hand.srk_label.text() and DEFAULT_LAMP_ID not in hand.srk_label.text()
        _name(hand, "B7", "tenth", 1980)
        assert "B7" not in hand.srk_label.text()            # (nor is it another's now)
        hand.by_hand.save(points)
        assert {(record["lamp_id"], record["name"]) for record in hand.saved} == {("B7", "tenth")}
        assert sum(len(record["points"]) for record in hand.saved) == 1
        assert hand.asked == []

    @pytest.mark.parametrize("files_it", [True, False])
    def test_one_nobody_has_named_is_not_filed_without_a_word(
            self, hand: Any, monkeypatch: pytest.MonkeyPatch, files_it: bool) -> None:
        questions: List[str] = []

        def question(_parent: Any, _title: str, text: str, *_more: Any) -> QMessageBox.StandardButton:
            questions.append(text)
            return QMessageBox.StandardButton.Yes if files_it else QMessageBox.StandardButton.No

        monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
        self._srk_of(hand, MEASURED, "")
        hand.by_hand.save([])
        assert questions == [t("msg.No_lamp_id_of_a_record", id=DEFAULT_LAMP_ID)]
        assert [self._is(record) for record in hand.saved] == [(MEASURED, DEFAULT_LAMP_ID, 0, 10.0)] * files_it
        # (said yes to, it stands where it is seen)
        assert hand.lamp_panel.typed_id() == (DEFAULT_LAMP_ID if files_it else "")

    def test_one_without_an_id_is_not_named_by_another_tube(self, hand: Any) -> None:
        self._srk_of(hand, MEASURED, "")
        _choose(hand, NEXT)
        hand.lamp_panel.lamp_id_edit.setText("C3")
        hand.by_hand.save([])
        assert [asked[:2] for asked in hand.asked] == [
            ({(MEASURED, DEFAULT_LAMP_ID)}, (NEXT, "C3"))]

    def test_nobody_named_it(self, hand: Any) -> None:
        self._srk_of(hand, MEASURED)
        hand.measurement_name_edit.setText("")
        hand.by_hand.save([])
        assert hand.saved[0]["name"] == "manual"

    @pytest.mark.parametrize("now", [(NEXT, "C3"), (MEASURED, "C3"), (MEASURED, "B2")])
    @pytest.mark.parametrize("under", ["measured", "now", None])
    def test_s_r_k_of_the_lamp_before(self, hand: Any, now: Tuple[str, str],
                                      under: Any) -> None:
        """Told to choose its tube again, the user saved it under the ID
        typed for the next one: the EL84 "A1" as "C3"."""
        self._srk_of(hand, MEASURED)
        _choose(hand, NEXT)
        _choose(hand, now[0])
        _name(hand, now[1], "third", 1999)
        before = (MEASURED, "A1")
        hand.under = {"measured": before, "now": now, None: None}[under]
        hand.by_hand.save([])
        assert hand.asked == [({before}, now, "S/R/K")]
        assert [self._is(saved) for saved in hand.saved] == (
            [(*hand.under, 0, 10.0)] if hand.under else [])
        if under == "measured":
            saved, = hand.saved
            assert saved["topology"] == TOPOLOGY_PENTODE and saved["zone"] == self.ZONE
            assert saved["name"] == "first"                 # not the one typed since
            assert hand.told == [("information",
                                  f"{MEASURED} · A1: {t('msg.Saved_srk')}")]
        elif under is None:
            assert hand.told == []

    def test_it_has_the_name_that_stood_for_its_tube(self, hand: Any) -> None:
        self._srk_of(hand, MEASURED)
        _choose(hand, NEXT)
        _name(hand, "C3", "third", 1999)
        hand.under = (MEASURED, "A1")
        hand.by_hand.save([])
        assert hand.saved[0]["name"] == "first"

    @pytest.mark.parametrize("now, kept", [
        ((NEXT, "C3"), False), ((MEASURED, "B2"), False), ((MEASURED, "A1"), True)])
    def test_s_r_k_in_the_record_of_a_scan_is_kept_there(
            self, hand: Any, now: Tuple[str, str], kept: bool) -> None:
        """Offered only for the lamp of that scan: the next one typed, "B2",
        got the S of "A1"."""
        self._srk_of(hand, MEASURED)
        hand.records.srk_of_the_scan = hand.srk.srk_results
        _choose(hand, now[0])
        hand.lamp_panel.lamp_id_edit.setText(now[1])
        hand.by_hand.save([])
        assert hand.asked == []
        assert [self._is(record)[:2] for record in hand.saved] == ([now] if kept else [])

    @pytest.mark.parametrize("under, records", [
        ((MEASURED, "A1"), [(NEXT, "C3", 1, None), (MEASURED, "A1", 0, 10.0)]),
        ((NEXT, "C3"), [(NEXT, "C3", 1, 10.0)]),
        (None, [(NEXT, "C3", 1, None)])])
    def test_points_of_the_lamp_on_the_panel_beside_it(
            self, hand: Any, under: Any, records: List[Tuple]) -> None:
        self._srk_of(hand, MEASURED)
        points = self._points_of(hand, (NEXT, "C3"))
        hand.under = under
        hand.by_hand.save(points)
        assert hand.asked == [({(MEASURED, "A1")}, (NEXT, "C3"), "S/R/K")]
        assert [self._is(record) for record in hand.saved] == records
        # the points were taken on a triode, whatever the S/R/K was of
        assert hand.saved[0]["scan"]["ug2_mode"] == TOPOLOGY_TRIODE
        (kind, text), = hand.told
        assert kind == "information" and len(text.splitlines()) == len(records)

    @pytest.mark.parametrize("under, records", [
        (None, [(NEXT, "C3", 0, 10.0)]),                # its own S/R/K is not lost
        ((NEXT, "C3"), [(NEXT, "C3", 1, 10.0)]),
        ((MEASURED, "A1"), [(MEASURED, "A1", 1, None), (NEXT, "C3", 0, 10.0)])])
    def test_points_of_the_lamp_before_beside_its_own(
            self, hand: Any, under: Any, records: List[Tuple]) -> None:
        points = self._points_of(hand, (MEASURED, "A1"))
        self._srk_of(hand, NEXT, "C3")
        hand.under = under
        hand.by_hand.save(points)
        what = t("msg.Points_of_the_tab", tab=t("tab.Manual"), count=1)
        assert hand.asked == [({(MEASURED, "A1")}, (NEXT, "C3"), what)]
        assert [self._is(record) for record in hand.saved] == records
        assert "lamp_type" not in points[0]             # the file holds readings alone

    def test_both_of_the_lamp_before_are_one_record(self, hand: Any) -> None:
        self._srk_of(hand, MEASURED)
        hand.srk._mode_of_run = TOPOLOGY_PENTODE            # as the point beside them
        points = self._points_of(hand, (MEASURED, "A1"))
        _choose(hand, NEXT)
        _name(hand, "C3", "third", 1999)
        hand.under = (MEASURED, "A1")
        hand.by_hand.save(points)
        (measured, now, what), = hand.asked
        assert (measured, now) == ({(MEASURED, "A1")}, (NEXT, "C3"))
        assert what.startswith("S/R/K, ")
        assert [self._is(record) for record in hand.saved] == [(MEASURED, "A1", 1, 10.0)]

    @pytest.mark.parametrize("srk_on, name", [
        (None, "manual"), ((MEASURED, "C3", 1, "third"), "manual"),
        ((NEXT, "A1", 1, "third"), "manual"), ((MEASURED, "A1", 1, "first"), "first")])
    def test_points_of_another_lamp_have_no_name_but_its_own(
            self, hand: Any, srk_on: Any, name: str) -> None:
        points = self._points_of(hand, (MEASURED, "A1"))
        hand.srk.srk_results = []
        hand.records.srk_measured_on = MeasuredOn(*srk_on) if srk_on else None
        _name(hand, "B2", "second", 1962)
        hand.under = (MEASURED, "A1")
        hand.by_hand.save(points)
        record, = hand.saved
        assert (record["lamp_id"], record["name"]) == ("A1", name)

    @pytest.mark.parametrize("readings, radio_tied, connection", [
        # the anode moved: the readings say it, whatever the radio says by now
        ([(200, 250), (250, 250), (300, 250)], True, TOPOLOGY_PENTODE),
        ([(200, 203), (250, 252), (300, 301)], False, TOPOLOGY_TRIODE_CONNECTED),
        # it stood, and they would read the same either way: the radio says it
        ([(250, 250), (251, 250)], False, TOPOLOGY_PENTODE),
        ([(250, 250), (251, 250)], True, TOPOLOGY_TRIODE_CONNECTED)])
    def test_s_r_k_of_another_connection_are_a_record_of_their_own(
            self, hand: Any, readings: List[Tuple[int, int]], radio_tied: bool,
            connection: str) -> None:
        """Measured triode-connected (K 21) and saved with points at a screen
        of 250 V, they were filed as of a pentode, or the points as tied."""
        points = [dict(point, ua=float(ua), ug2=float(ug2)) for point, (ua, ug2) in zip(
            self._points_of(hand, *[(MEASURED, "A1")] * len(readings)), readings)]
        self._srk_of(hand, MEASURED)
        hand.ug2_track_radio.setChecked(radio_tied)
        hand.ug2_sweep_radio.setChecked(not radio_tied)
        hand.by_hand.save(points)
        kept = [(len(record["points"]), record["srk"]["s"], record["scan"]["ug2_mode"],
                 record["scan"]["ug2_track_ua"], len(record["srk_points"]))
                for record in hand.saved]
        tied = TOPOLOGY_TRIODE_CONNECTED
        assert kept == ([(len(points), 10.0, tied, True, 1)] if connection == tied else
                        [(len(points), None, connection, False, 0), (0, 10.0, tied, True, 1)])
        assert hand.asked == [] and {record["lamp_id"] for record in hand.saved} == {"A1"}
        # the zone is that of the S/R/K; points alone have the one that stands
        assert [record["zone"] == self.ZONE for record in hand.saved] == (
            [True] if connection == tied else [False, True])
        (_kind, text), = hand.told
        assert len(text.splitlines()) == len(hand.saved)

    @pytest.mark.parametrize("tied", [False, True])
    def test_points_that_do_not_show_it_go_by_the_controls_of_their_tube(
            self, hand: Any, tied: bool) -> None:
        """As they stood for it, not for the pentode chosen since."""
        def radio(tied: bool) -> None:
            (hand.ug2_track_radio if tied else hand.ug2_sweep_radio).setChecked(True)

        points = self._points_of(hand, (MEASURED, "A1"))
        hand.srk.srk_results = []
        radio(tied)
        _choose(hand, THIRD)
        radio(not tied)
        hand.under = (MEASURED, "A1")
        hand.by_hand.save(points)
        assert hand.saved[0]["scan"]["ug2_mode"] == (
            TOPOLOGY_TRIODE_CONNECTED if tied else TOPOLOGY_PENTODE)

    def test_points_taken_without_a_tube_are_of_no_lamp(self, window: Any) -> None:
        window.manual_tab.get_current_lamp = lambda: None
        self._points_of(window, (MEASURED, "A1"))
        assert window.manual_tab.lamps_of_points() == set()

    def test_a_triode_has_one_connection(self, hand: Any) -> None:
        """Whatever the S/R/K were taken for before its type was put right."""
        points = [dict(point, ua=ua, ug2=0.0) for point, ua in zip(
            self._points_of(hand, (NEXT, "C3"), (NEXT, "C3")), (100.0, 250.0))]
        self._srk_of(hand, NEXT, "C3")
        hand.by_hand.save(points)
        record, = hand.saved
        assert self._is(record) == (NEXT, "C3", 2, 10.0)
        assert (record["scan"]["ug2_mode"], record["topology"]) == (TOPOLOGY_TRIODE, TOPOLOGY_TRIODE)

    def test_s_r_k_taken_for_those_of_a_triode_are_not_of_one(self, hand: Any) -> None:
        self._srk_of(hand, MEASURED)
        hand.srk._mode_of_run = TOPOLOGY_TRIODE
        hand.by_hand.save([])
        assert hand.saved[0]["scan"]["ug2_mode"] == TOPOLOGY_PENTODE

    def test_points_alone_take_the_connection_of_their_tube(self, hand: Any) -> None:
        points = self._points_of(hand, (MEASURED, "A1"))
        _choose(hand, NEXT)
        hand.srk._mode_of_run = TOPOLOGY_TRIODE_CONNECTED   # of some S/R/K before
        hand.under = (MEASURED, "A1")
        hand.by_hand.save(points)
        record, = hand.saved
        assert (record["topology"], record["scan"]["ug2_mode"]) == (
            TOPOLOGY_PENTODE, TOPOLOGY_PENTODE)
        assert record["scan"]["ua"] == {"start": 250.0, "stop": 250.0, "step": 0}
        assert record["scan"]["uh"] == 6.3 and record["srk_results"] == []

    @pytest.mark.parametrize("second", [(NEXT, "C3"), (MEASURED, "B2")])
    def test_points_of_two_lamps_are_asked_about_together(
            self, hand: Any, second: Tuple[str, str]) -> None:
        points = self._points_of(hand, (MEASURED, "A1"), second)
        hand.by_hand.save(points)
        assert [asked[:2] for asked in hand.asked] == [({(MEASURED, "A1"), second}, second)]

    def test_points_left_out_are_not_asked_about(self, hand: Any) -> None:
        self._points_of(hand, (MEASURED, "A1"))
        self._srk_of(hand, NEXT, "C3")
        hand.by_hand.save([])
        assert hand.asked == [] and len(hand.saved) == 1

    def test_cleared_points_are_forgotten(self, window: Any) -> None:
        self._points_of(window, (MEASURED, "A1"), (NEXT, "C3"))
        assert window.manual_tab.lamps_of_points() == {(MEASURED, "A1"), (NEXT, "C3")}
        window.manual_tab._clear_points()
        assert window.manual_tab.lamps_of_points() == set()

    @pytest.mark.parametrize("measured, offered", [
        ({(MEASURED, "A1")}, [f"{MEASURED} · A1", f"{NEXT} · C3"]),
        ({(MEASURED, "A1"), (NEXT, "C3")}, [f"{NEXT} · C3"])])
    @pytest.mark.parametrize("press", [0, 1, 2, None])
    def test_the_question(self, window: Any, monkeypatch: pytest.MonkeyPatch,
                          measured: Any, offered: List[str], press: Any) -> None:
        seen: Dict[str, Any] = {}

        def shown(box: QMessageBox) -> int:
            named = {button.text(): button for button in box.buttons()}
            seen.update(text=box.text(), named=set(named), default=box.defaultButton().text(),
                        escape=box.escapeButton().text())
            answers = [*offered, t("msg.Do_not_save")]
            seen["pressed"] = (named[answers[press]]
                               if press is not None and press < len(answers) else None)
            return 0

        monkeypatch.setattr(QMessageBox, "exec", shown)
        monkeypatch.setattr(QMessageBox, "clickedButton", lambda _box: seen["pressed"])
        under = window.by_hand._ask_under_which_lamp(measured, (NEXT, "C3"), "S/R/K")
        assert seen["named"] == {*offered, t("msg.Do_not_save")}
        assert (seen["default"], seen["escape"]) == (offered[0], t("msg.Do_not_save"))
        assert "S/R/K" in seen["text"] and f"{MEASURED} · A1" in seen["text"]
        assert f"{NEXT} · C3" in seen["text"] and "%{" not in seen["text"]
        lamps = [tuple(name.split(" · ")) for name in offered]
        assert under == (lamps[press] if press is not None and press < len(lamps) else None)


class TestTheManualPointsOnThePlots:

    _points_of = TestARecordMadeByHand._points_of
    POINT = TestARecordMadeByHand.POINT

    def test_are_of_the_tube_they_were_taken_on(self, window: Any) -> None:
        """A report of them was headed by the tube chosen next."""
        points = self._points_of(window, (MEASURED, "A1"), (MEASURED, "A1"))
        _choose(window, NEXT)
        window.lamp_panel.lamp_id_edit.setText("C3")
        window._on_manual_add_to_main_plot(points)
        plots = window.plot_mgr
        sid, = {point["series_id"] for point in plots.points}
        assert (plots.series_tube_type(sid), plots.series_lamp_id(sid)) == (MEASURED, "A1")
        entry = window.exports._csv_entry(sid, plots.points)
        assert (entry["lamp_type"], entry["lamp_id"]) == (MEASURED, "A1")
        assert [source.stem for source in window.exports.utd_sources()] == [MEASURED]

    def test_an_id_typed_afterwards_does_not_name_them(self, window: Any) -> None:
        points = self._points_of(window, (MEASURED, DEFAULT_LAMP_ID))
        window.lamp_panel.lamp_id_edit.setText("L2")
        window._on_manual_add_to_main_plot(points)
        assert (window.plot_mgr.series_lamp_id(window.plot_mgr.points[0]["series_id"])
                == DEFAULT_LAMP_ID)

    def test_taken_on_two_lamps_they_are_of_no_one_of_them(self, window: Any) -> None:
        points = self._points_of(window, (MEASURED, "A1"), (NEXT, "C3"))
        window._on_manual_add_to_main_plot(points)
        assert window.plot_mgr.series_tube_type(window.plot_mgr.points[0]["series_id"]) == ""
