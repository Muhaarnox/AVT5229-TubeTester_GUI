"""A measurement report is about one series, with that series' own data.

The plot may hold the current scan, measurements shown from Compare and
the points of fitted models at once. The report took its heading from
whichever file was shown last, its tube and lamp id from the controls
of the NEXT run, its points and its verdict from every series together
and counted the points of a model as scan points. It is now the report
of the series of calculation: the tube, the lamp, the record, the
S/R/K, the points and the pictures are that series' own.
"""

from __future__ import annotations

import copy
import dataclasses
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterator, List, Optional, Tuple
from unittest.mock import MagicMock

import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from app.export_manager import named_apart
from app.report import ReportStage, build_report_lines
from i18n_setup import available_locales, t, translator_for
from lm19.amp_engine import VIEW_ERR_NO_DATA, AmpParams
from lm19.amplifier.constants import CIRCUIT_PP, CIRCUIT_SE, DIST_ERR_FEW_INTERSECTIONS
from lm19.analysis import average_srk
from lm19.app_config import AppConfig
from lm19.config import LampConfig, find_lamp
from lm19.constants import (
    MODEL_TYPE_KOREN,
    SRK_METHOD_COMPUTED,
    SRK_METHOD_MEASURED,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.plotting.grids import RUN_MODE_KEY, RUN_SECTION_KEY
from lm19.scan.events import (
    CURVE_OUTCOMES_KEY,
    CURVE_STATUS_COMPLETED,
    CURVE_STATUS_PA_PARTIAL,
)

SCAN, SHOWN_A, SHOWN_B, MODEL = 0, 1, 2, 5
SCAN_META = {"name": "the scan", "timestamp": "2026-11-28T10:00:00",
             "lamp_id": "S7", "mfg_date": "1959-02",
             "srk": {"s": 3.3, "r": 9.0, "k": 29.7}}
META_A = {"name": "file A", "timestamp": "2026-11-25T06:16:43",
          "mfg_date": "1968-04", "srk": {"s": 11.2, "r": None, "k": None},
          "scan": {"ug2_mode": TOPOLOGY_PENTODE, "ug1": {"start": -12.3, "stop": -2.3, "step": 1.0}}}
META_B = {"name": "file B", "timestamp": "2026-11-26T07:00:00",
          "srk": {"s": 2.1, "r": 7.5, "k": 15.8}}


def _points(sid: int, count: int, **carried: object) -> List[Dict]:
    return [dict({"ua": 50.0 * (n + 1), "ug1": -2.0, "ug2": 250.0,
                  "ia": 3.0 + n + sid, "series_id": sid}, **carried)
            for n in range(count)]


def _fill(window, *, scan: bool = True, model: bool = True) -> None:
    """A scan, two measurements shown from Compare (an EL84 and a
    6N6P) and a model fitted to the first of them."""
    plots = window.plot_mgr
    shown = (_points(SHOWN_A, 4, lamp_type="EL84", lamp_id="E1",
                     **{RUN_MODE_KEY: TOPOLOGY_PENTODE})
             + _points(SHOWN_B, 5, lamp_type="6N6P", lamp_id="T2", ug2=0.0,
                       **{RUN_MODE_KEY: TOPOLOGY_TRIODE}))
    plots.points = (_points(SCAN, 3) if scan else []) + shown
    plots.scan_tube_type = "ECC82" if scan else ""
    window.records.scan = SCAN_META if scan else None
    window._on_compare_show_main_plot(
        shown, {SHOWN_A: "file A", SHOWN_B: "file B"}, {}, {},
        {SHOWN_A: META_A, SHOWN_B: META_B})
    if model:
        # (stands for a model of the first of them: the plots draw its line)
        plots.points = plots.points + _points(MODEL, 9)
        plots.series_models[MODEL] = SimpleNamespace(
            model_type=MODEL_TYPE_KOREN, topology=TOPOLOGY_PENTODE,
            ia=lambda ua, ug1, ug2: 3.0 + ua / 50.0)
        plots.series_model_parents[MODEL] = SHOWN_A
        plots.series_labels[MODEL] = "Koren of file A"
    plots.refresh_lamp_combos()


def _choose(window, sid: int) -> None:
    combo = window.lamp_calc_combo
    index = combo.findData(sid)
    assert index >= 0, f"series {sid} is not offered for calculation"
    combo.setCurrentIndex(index)


def _exported(window, monkeypatch) -> Dict:
    spy = MagicMock()
    monkeypatch.setattr("app.plots_export.export_pdf", spy)
    window.exports.pdf()
    spy.assert_called_once()
    return spy.call_args.kwargs


class TestTheSeriesOfTheReport:

    def test_the_scan_is_reported_with_its_own_data(
        self, window, monkeypatch,
    ) -> None:
        _fill(window)
        _choose(window, SCAN)
        sent = _exported(window, monkeypatch)
        assert sent["points"] == _points(SCAN, 3)
        assert sent["tube_type"] == "ECC82"
        assert sent["scan_meta"] is SCAN_META
        assert sent["srk_results"] == [SCAN_META["srk"]]
        assert sent["srk_basis"] is None
        # another tube is selected by now: the panel describes that one
        assert window.lamp_combo.currentText() != "ECC82"
        assert (sent["lamp_id"], sent["mfg_date"]) == ("S7", "1959-02")

    def test_the_next_lamp_of_the_type_does_not_rename_the_scan(
        self, window, monkeypatch,
    ) -> None:
        """Its ID is typed before its own scan: the report and the SPICE file
        of the scan before went out under it."""
        _fill(window, model=False)
        _choose(window, SCAN)
        window.lamp_combo.setCurrentIndex(window.lamp_combo.findText("ECC82"))
        window.lamp_panel.lamp_id_edit.setText("S8")
        window.lamp_panel.mfg_date_cb.setChecked(True)
        assert window.lamp_panel.mfg_date() not in ("", "1959-02")
        sent = _exported(window, monkeypatch)
        assert (sent["lamp_id"], sent["mfg_date"]) == ("S7", "1959-02")
        assert window.records.mfg_date_of(SCAN) == "1959-02"
        assert window.amplifier.report.subject(AmpParams(series_id=SCAN)) == ("ECC82", "S7")

    @pytest.mark.parametrize("sid, date", [
        (SCAN, "1959-02"), (SHOWN_A, "1968-04"), (SHOWN_B, ""), (MODEL, "1968-04")])
    def test_the_date_of_every_series_is_that_of_its_lamp(
        self, window, sid, date,
    ) -> None:
        """A SPICE file asks by the series: the date on the panel went into
        the files of every lamp."""
        _fill(window)
        window.lamp_panel.mfg_date_cb.setChecked(True)
        assert window.lamp_panel.mfg_date() not in ("", date)
        assert window.records.mfg_date_of(sid) == date

    def test_the_amplifier_report_names_the_lamp_of_the_scan(self, window) -> None:
        _fill(window)
        assert window.amplifier.report.subject(AmpParams(series_id=SCAN)) == ("ECC82", "S7")
        assert window.amplifier.report.subject(AmpParams(series_id=SHOWN_A)) == ("EL84", "E1")

    @pytest.mark.parametrize("sid, mode", [
        (SHOWN_A, TOPOLOGY_PENTODE), (SHOWN_B, TOPOLOGY_TRIODE),
    ])
    def test_the_report_is_told_the_mode_of_its_series(
        self, window, monkeypatch, sid, mode,
    ) -> None:
        """The mode is read off the data of the series: the report of a
        triode shown next to a pentode is a report of a triode."""
        _fill(window)
        _choose(window, sid)
        sent = _exported(window, monkeypatch)
        assert sent["mode"] == mode
        assert sent["mode"] == window.plot_mgr.series_topology(sid)

    def test_the_mode_of_a_tied_series_is_tied(
        self, window, monkeypatch,
    ) -> None:
        _fill(window)
        window.plot_mgr.series_ug2_track[SHOWN_A] = True
        _choose(window, SHOWN_A)
        assert _exported(window, monkeypatch)["mode"] == (
            TOPOLOGY_TRIODE_CONNECTED)

    @pytest.mark.parametrize("sid, tube, lamp_id, meta, count", [
        (SHOWN_A, "EL84", "E1", META_A, 4),
        (SHOWN_B, "6N6P", "T2", META_B, 5),
    ])
    def test_a_shown_measurement_is_reported_with_its_own_data(
        self, window, monkeypatch, sid, tube, lamp_id, meta, count,
    ) -> None:
        _fill(window)
        _choose(window, sid)
        sent = _exported(window, monkeypatch)
        assert len(sent["points"]) == count
        assert {p["series_id"] for p in sent["points"]} == {sid}
        assert (sent["tube_type"], sent["lamp_id"]) == (tube, lamp_id)
        assert sent["scan_meta"] is meta
        assert sent["srk_results"] == [meta["srk"]]
        assert sent["mfg_date"] == meta.get("mfg_date", "")
        assert sent["lamp"] is not None
        assert sent["lamp"].tube_type == tube

    def test_a_model_stands_for_the_series_it_was_fitted_to(
        self, window, monkeypatch,
    ) -> None:
        _fill(window)
        _choose(window, MODEL)
        sent = _exported(window, monkeypatch)
        assert {p["series_id"] for p in sent["points"]} == {SHOWN_A}
        assert sent["tube_type"] == "EL84"

    def test_the_points_of_a_model_are_never_counted(
        self, window, monkeypatch,
    ) -> None:
        _fill(window)
        for sid in (SCAN, SHOWN_A, SHOWN_B):
            _choose(window, sid)
            sent = _exported(window, monkeypatch)
            assert all(p["series_id"] != MODEL for p in sent["points"])

    def test_without_a_scan_the_first_measured_series_is_reported(
        self, window, monkeypatch,
    ) -> None:
        _fill(window, scan=False)
        window.lamp_calc_combo.setCurrentIndex(-1)
        sent = _exported(window, monkeypatch)
        assert {p["series_id"] for p in sent["points"]} == {SHOWN_A}
        assert sent["scan_meta"] is META_A

    def test_a_file_without_a_record_has_none(
        self, window, monkeypatch,
    ) -> None:
        _fill(window)
        window.plot_mgr.series_meta.pop(SHOWN_B)
        _choose(window, SHOWN_B)
        sent = _exported(window, monkeypatch)
        assert sent["scan_meta"] is None
        assert sent["srk_results"] == [] and sent["mfg_date"] == ""

    def test_nothing_measured_is_told_by_the_exporter(
        self, window, monkeypatch,
    ) -> None:
        shown: List[str] = []
        monkeypatch.setattr(
            QMessageBox, "warning",
            lambda parent, title, text, *a, **k: shown.append(text))
        window.plot_mgr.points = []
        window.exports.pdf()
        assert shown == [t("msg.Op_no_data")]

    def test_a_plot_of_model_points_alone_has_nothing_to_report(
        self, window, monkeypatch,
    ) -> None:
        plots = window.plot_mgr
        plots.points = _points(SCAN, 4)
        plots.series_models[SCAN] = object()
        assert plots.report_series() is None
        sent = _exported(window, monkeypatch)
        assert sent["points"] == []


class TestThePicturesShowThatSeriesAlone:

    def test_the_export_is_given_the_context_of_its_series(
        self, window, monkeypatch,
    ) -> None:
        _fill(window, model=False)
        _choose(window, SHOWN_B)
        sent = _exported(window, monkeypatch)
        plots = window.plot_mgr
        assert plots._get_display_points() == [
            p for p in plots.points]
        with sent["one_series"]():
            assert {p["series_id"] for p in plots._get_display_points()} == {
                SHOWN_B}
        assert len(plots._get_display_points()) == len(plots.points)

    def test_the_plots_are_drawn_for_it_and_drawn_back(
        self, window, monkeypatch,
    ) -> None:
        _fill(window)
        plots = window.plot_mgr
        drawn: List[Tuple[str, object]] = []
        # (at once for the pictures; back in turn, the window hears its buttons)
        at_once, in_turn = "_draw_the_lines_at_once", "render_line_plots"
        for way in (at_once, in_turn):
            monkeypatch.setattr(plots, way, lambda way=way: drawn.append((way, plots._only_series)))
        with plots.only_series(SHOWN_A):
            assert drawn == [(at_once, SHOWN_A)]
        assert drawn == [(at_once, SHOWN_A), (in_turn, None)]

    def test_a_failure_while_taking_them_still_draws_back(
        self, window, monkeypatch,
    ) -> None:
        _fill(window)
        plots = window.plot_mgr
        monkeypatch.setattr(plots, "render_line_plots", lambda: None)
        with pytest.raises(RuntimeError):
            with plots.only_series(SHOWN_A):
                raise RuntimeError("the exporter failed")
        assert plots._only_series is None

    def test_the_pictures_are_taken_inside_the_context(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        import app.exports.pdf as pdf
        from contextlib import contextmanager
        from PySide6.QtWidgets import QFileDialog

        inside: List[bool] = []
        state = {"alone": False}

        @contextmanager
        def alone():
            state["alone"] = True
            try:
                yield
            finally:
                state["alone"] = False

        monkeypatch.setattr(
            pdf, "render_plot_pixmap",
            lambda widget: inside.append(state["alone"]) or MagicMock())
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName",
            lambda *a, **k: (str(tmp_path / "r.pdf"), ""))
        monkeypatch.setattr("app.report.generate_pdf_report",
                            lambda **kwargs: None)
        for kind in ("information", "critical"):
            monkeypatch.setattr(QMessageBox, kind, lambda *a, **k: None)
        pdf.export_pdf(
            parent=None, points=_points(SCAN, 3), tube_type="ECC82",
            lamp_id="X", lamp=None, srk_results=[],
            plot_widget=MagicMock(), transfer_widget=MagicMock(),
            one_series=alone)
        assert inside == [True, True]
        assert state["alone"] is False


class TestTheRecordsOfTheSeries:

    def test_clearing_the_shown_series_takes_their_records(
        self, window,
    ) -> None:
        _fill(window)
        window.plot_mgr.clear_series([SHOWN_A, SHOWN_B])
        assert window.plot_mgr.series_meta == {}

    def test_clearing_everything_takes_every_record(self, window) -> None:
        _fill(window)
        window.plot_mgr.clear_all()
        assert window.plot_mgr.series_meta == {}

    def test_compare_sends_the_record_of_every_shown_measurement(
        self, qapp,
    ) -> None:
        from app.compare_tab import CompareTab

        tab = CompareTab()
        try:
            tab.rows.entries = [
                {"name": "A", "lamp_type": "EL84", "lamp_id": "E1",
                 "timestamp": META_A["timestamp"],
                 "points": _points(0, 2), "data": dict(META_A)},
                {"name": "no record", "lamp_type": "EL84", "lamp_id": "E9",
                 "timestamp": "2026-11-27T00:00:00",
                 "points": _points(0, 2)},
                {"name": "B", "lamp_type": "6N6P", "lamp_id": "T2",
                 "timestamp": META_B["timestamp"],
                 "points": _points(0, 2), "data": dict(META_B)},
            ]
            tab.rows.render()
            tab.table.selectAll()
            sent: List[tuple] = []
            tab.show_on_main_plot.connect(lambda *args: sent.append(args))
            tab._show_selected_on_main_plot()
            records = sent[0][4]
            assert records == {1: META_A, 3: META_B}
            # each record under the series its points were given
            for sid, record in records.items():
                ids = {p["lamp_id"] for p in sent[0][0]
                       if p["series_id"] == sid}
                assert ids == {"E1"} if record == META_A else ids == {"T2"}
        finally:
            tab.close()


class TestSrkOfSeveralResults:

    def test_a_result_with_s_alone_still_gives_its_s(self) -> None:
        assert average_srk([{"s": 12.0, "r": None, "k": None}]) == {
            "s": 12.0, "r": None, "k": None}

    def test_each_value_is_averaged_over_the_results_that_carry_it(
        self,
    ) -> None:
        averaged = average_srk([
            {"s": 10.0, "r": 4.0, "k": 40.0},
            {"s": 14.0, "r": None, "k": None},
            {"s": 12.0, "r": 6.0}])
        # (4.8 is the resistance of the mean of the two slopes over the anode)
        assert averaged == pytest.approx({"s": 12.0, "r": 4.8, "k": 40.0})

    def test_a_repeat_lost_in_the_noise_does_not_draw_the_others_after_it(self) -> None:
        """Nine repeats of a tube of 40 kOhm, and one that saw next to no slope
        over the anode: a hundredth of it. The mean of the resistances is 436."""
        runs = [{"s": 11.0, "r": 40.0, "k": 440.0}] * 9 + [{"s": 11.0, "r": 4000.0, "k": 44000.0}]
        averaged = average_srk(runs)
        assert averaged["r"] == pytest.approx(40.0 / 0.901, rel=0.01)
        assert averaged["k"] == pytest.approx(averaged["s"] * averaged["r"])

    @pytest.mark.parametrize("slopes, mean", [((0.0,), 0.0), ((0.01, -0.02, -0.02), -0.01)])
    def test_a_tube_that_draws_nothing_has_a_slope_of_nought(self, slopes, mean) -> None:
        """It was measured, and it has a result: there was none, and an error of
        the program came in its place."""
        averaged = average_srk([{"s": s, "r": None, "k": None} for s in slopes])
        assert averaged == {"s": pytest.approx(mean), "r": None, "k": None}

    def test_no_result_with_s_is_no_result(self) -> None:
        assert average_srk([]) is None
        assert average_srk([{"s": None, "r": 4.0, "k": 1.0}]) is None


# ── the S/R/K a report of the scan prints ──────────────────────────────


class TestTheSrkOfTheScan:
    """The scan is the one series whose S/R/K can also be measured by a
    run of their own after it was recorded; whatever stood in the
    controller before belongs to an earlier measurement."""

    LATER = [{"s": 4.0, "r": 8.0, "k": 32.0},
             {"s": None, "r": None, "k": None},
             {"s": 4.4, "r": 8.4, "k": 37.0}]
    ZONE = {"ua_min": 100.0, "ua_max": 120.0, "ug1_min": -3.0,
            "ug1_max": -1.0, "ug2": 200.0}

    def test_results_measured_after_the_record_are_the_newer_ones(
        self, window, monkeypatch,
    ) -> None:
        _fill(window)
        _choose(window, SCAN)
        window.records.srk_of_the_scan = window.srk.srk_results
        window.srk.srk_results = self.LATER
        window.srk.results_zone = self.ZONE
        sent = _exported(window, monkeypatch)
        assert sent["srk_results"] is self.LATER
        basis = sent["srk_basis"]
        assert basis.method == SRK_METHOD_MEASURED
        assert basis.zone is self.ZONE
        assert basis.runs == len(self.LATER)

    RECORD = dict(SCAN_META, tube_type="ECC82", scan={"an": 1})

    @staticmethod
    def _measured_by_the_button(window, tube: str, lamp_id: str, anode: int) -> None:
        """As the button does it, the run itself left out."""
        window.lamp_combo.setCurrentIndex(window.lamp_combo.findText(tube))
        window.lamp_panel.lamp_id_edit.setText(lamp_id)
        (window.lamp_panel.anode_2 if anode == 2 else window.lamp_panel.anode_1).setChecked(True)
        window.srk.measure = MagicMock()
        window.conn_mgr._client = MagicMock()
        window._may_run_on_the_heater_as_it_is = lambda: True
        window._measure_srk()
        assert window.srk.measure.call_count == 1
        window.srk.srk_results = [{"s": 4.0, "r": 8.0, "k": 32.0}]

    @pytest.mark.parametrize("tube, lamp_id, anode, own", [
        ("ECC82", "S7", 1, True),
        ("ECC82", "S8", 1, False),          # the next lamp of the type
        ("ECC82", "S7", 2, False),          # its other section
        ("ECC83", "S7", 1, False)])
    def test_those_of_the_next_lamp_are_not_the_scans(
        self, window, monkeypatch, tube, lamp_id, anode, own,
    ) -> None:
        """Measured with the scan before still on the plots, and printed in
        the report of it."""
        _fill(window, model=False)
        _choose(window, SCAN)
        window.records.scan = self.RECORD
        window.records.srk_of_the_scan = window.srk.srk_results
        self._measured_by_the_button(window, tube, lamp_id, anode)
        # whatever is typed afterwards: they are of the lamp measured
        window.lamp_panel.lamp_id_edit.setText("NEXT")
        sent = _exported(window, monkeypatch)
        assert sent["srk_results"] == (window.srk.srk_results if own else [SCAN_META["srk"]])

    @pytest.mark.parametrize("saved_as, points, s", [
        ("ECC82", 0, 4.0), ("ECC82", 1, 4.0), ("KT88", 1, None)])
    def test_a_manual_record_does_not_take_those_of_another_type(
        self, window, monkeypatch, saved_as, points, s,
    ) -> None:
        """Save of the S/R/K zone, after another tube was chosen: its line
        had no figures, and its file had those of the tube before. The ID
        may be typed after the measurement, the type is not."""
        self._measured_by_the_button(window, "ECC82", "S7", 1)
        window.srk.srk_points = [{"ua": 100.0}]
        window.lamp_combo.setCurrentIndex(window.lamp_combo.findText(saved_as))
        window.lamp_panel.lamp_id_edit.setText("typed later")
        saved = MagicMock()
        monkeypatch.setattr(window.by_hand, "_save", saved)
        monkeypatch.setattr(window.by_hand, "_ask_under_which_lamp",
                            lambda *_a: None if s is None else window._lamp_on_the_panel())
        monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
        window.by_hand.save(_points(SCAN, points))
        record = saved.call_args.args[0]
        assert (record["tube_type"], record["srk"]["s"]) == (saved_as, s)
        assert bool(record["srk_points"]) is bool(record["srk_results"]) is (s is not None)

    def test_those_measured_after_a_scan_are_of_its_lamp(self, window) -> None:
        """The measurement the scan goes on with names the lamp of the RUN,
        not the one typed for the next."""
        window.lamp_combo.setCurrentIndex(window.lamp_combo.findText("ECC82"))
        window.lamp_panel.lamp_id_edit.setText("S7")
        window.run_labels.freeze()
        window._scan_run_ctx = dataclasses.replace(window._run_ctx_for_finish(), an=2)
        window.srk_measure_separately.setChecked(True)
        window.conn_mgr = MagicMock(is_connected=True)
        window.srk.measure_after_scan = MagicMock()
        window.scan_ctrl.scan_was_stopped = False
        window._on_scan_finished(_points(SCAN, 3))
        assert window.srk.measure_after_scan.called
        assert window.records.srk_measured_on[:3] == ("ECC82", "S7", 2)

    def test_results_standing_since_before_the_record_are_not_its_own(
        self, window, monkeypatch,
    ) -> None:
        _fill(window)
        _choose(window, SCAN)
        window.srk.srk_results = self.LATER
        window.records.srk_of_the_scan = self.LATER
        sent = _exported(window, monkeypatch)
        assert sent["srk_results"] == [SCAN_META["srk"]]
        assert sent["srk_basis"] is None

    def test_later_results_without_a_value_leave_the_record(
        self, window, monkeypatch,
    ) -> None:
        _fill(window)
        _choose(window, SCAN)
        window.records.srk_of_the_scan = []
        window.srk.srk_results = [{"s": None, "r": None, "k": None}]
        sent = _exported(window, monkeypatch)
        assert sent["srk_results"] == [SCAN_META["srk"]]

    def test_a_shown_measurement_never_takes_them(
        self, window, monkeypatch,
    ) -> None:
        _fill(window)
        _choose(window, SHOWN_A)
        window.srk.srk_results = self.LATER
        sent = _exported(window, monkeypatch)
        assert sent["srk_results"] == [META_A["srk"]]
        assert sent["srk_basis"] is None

    def test_a_scan_without_srk_in_its_record_has_none(
        self, window, monkeypatch,
    ) -> None:
        _fill(window)
        _choose(window, SCAN)
        window.records.scan = {"name": "bare"}
        assert _exported(window, monkeypatch)["srk_results"] == []


class TestTheRecordOfTheScan:

    def test_the_complete_measurement_becomes_the_record(
        self, window, monkeypatch,
    ) -> None:
        """The measurement the scan flow hands over — with its S/R/K,
        how they were obtained and how the curves ended — is what a
        report of the scan describes."""
        saved: List[tuple] = []
        # (a connection straight to the saving slot would run the real
        # one: it must find nothing to write with)
        monkeypatch.setattr("app.main_window_scan.save_with_recovery",
                            lambda *a, **k: None)
        monkeypatch.setattr(
            window, "_save_and_display_measurement",
            lambda measurement, points: saved.append((measurement, points)))
        results = [{"s": 1.0, "r": 2.0, "k": 2.0}]
        window.srk.srk_results = results
        measurement = {"tube_type": "EL84", "lamp_id": "L1", "name": "n",
                       "timestamp": "2026-11-28T10:00:00", "points": [],
                       "srk": {"s": 1.0, "r": 2.0, "k": 2.0},
                       "srk_method": SRK_METHOD_COMPUTED}
        points = _points(SCAN, 2)
        window.plot_mgr.points = points
        window.srk.measurement_ready.emit(measurement, points)
        assert window.records.scan is measurement
        assert window.records.srk_of_the_scan is results
        assert saved == [(measurement, points)]

    def test_the_record_says_what_the_run_was_protected_by(
        self, window,
    ) -> None:
        """The limits of the card, with the allowances set: the Pa field of
        the plots draws, and protects nothing."""
        lamp = find_lamp(window.lamps, window.lamp_combo.currentText())
        window.pa_max_input.setValue(lamp.pa_max * 2)
        window.pa_over_pct.setValue(7.0)
        window.pig2_over_pct.setValue(3.0)
        window._pig2_max_val = 1.75
        scan = window._build_scan_metadata()["scan"]
        assert (scan["pa_max_w"], scan["pa_over_pct"], scan["pig2_max_w"],
                scan["pig2_over_pct"]) == (lamp.pa_max, 7.0, 1.75, 3.0)

    def test_a_tube_without_a_screen_limit_records_none(
        self, window,
    ) -> None:
        window._pig2_max_val = None
        assert window._build_scan_metadata()["scan"]["pig2_max_w"] == 0.0

    def test_the_finished_run_records_how_its_curves_ended(
        self, window,
    ) -> None:
        window.run_labels.freeze()
        window._scan_summary = {"curves": [
            {"status": CURVE_STATUS_PA_PARTIAL},
            {"status": CURVE_STATUS_COMPLETED},
            {"status": CURVE_STATUS_PA_PARTIAL}]}
        meta, _zone = window._meta_and_zone_of_run(
            window._run_ctx_for_finish())
        assert meta[CURVE_OUTCOMES_KEY] == {
            CURVE_STATUS_PA_PARTIAL: 2, CURVE_STATUS_COMPLETED: 1}

    def test_a_run_that_gave_no_summary_records_no_outcome(
        self, window,
    ) -> None:
        window.run_labels.freeze()
        window._scan_summary = None
        meta, _zone = window._meta_and_zone_of_run(
            window._run_ctx_for_finish())
        assert CURVE_OUTCOMES_KEY not in meta


# ── the stage of the working line ──────────────────────────────────────


FIGURES = {"hd2": 1.0, "hd3": 0.5, "ua_0": 200.0, "ia_0": 30.0}


def _line(window, monkeypatch, *, shown: bool = True,
          view: object = "computed", series: Optional[int] = None,
          **params: object) -> AmpParams:
    """A working line standing on the plot (or not), computed on the
    series ``series`` of the amplifier panel."""
    if view == "computed":
        view = SimpleNamespace(error=None, hd=dict(FIGURES), hd_error=None)
    line = SimpleNamespace(shown=shown, view=view, set_visible=MagicMock())
    monkeypatch.setattr(window, "working_line", line)
    monkeypatch.setattr(window.exports, "_line", line)
    stage = AmpParams(series_id=series, **params)
    monkeypatch.setattr(window.amplifier.stage, "as_analysed", lambda: stage)
    window.plot_renderer._load_line_analysis = FIGURES
    return stage


class TestTheStageOfTheReport:

    def test_the_stage_of_the_line_on_the_plot(
        self, window, monkeypatch,
    ) -> None:
        _fill(window)
        params = _line(window, monkeypatch)
        stage = window.exports.stage_of(SCAN)
        assert stage.params is params
        assert stage.figures is FIGURES
        assert stage.failure is None and stage.tube_b == ""

    def test_an_analysis_that_gave_no_figures_says_why(
        self, window, monkeypatch,
    ) -> None:
        _fill(window)
        failed = SimpleNamespace(error=None, hd=None,
                                 hd_error=DIST_ERR_FEW_INTERSECTIONS)
        _line(window, monkeypatch, view=failed)
        assert window.exports.stage_of(SCAN).failure == (
            DIST_ERR_FEW_INTERSECTIONS)

    def test_figures_in_hand_are_no_failure(
        self, window, monkeypatch,
    ) -> None:
        _fill(window)
        odd = SimpleNamespace(error=None, hd=dict(FIGURES),
                              hd_error=DIST_ERR_FEW_INTERSECTIONS)
        _line(window, monkeypatch, view=odd)
        assert window.exports.stage_of(SCAN).failure is None

    @pytest.mark.parametrize("line", [
        dict(shown=False), dict(view=None),
        dict(view=SimpleNamespace(error=VIEW_ERR_NO_DATA, hd=None,
                                  hd_error=None)),
    ])
    def test_no_line_on_the_plot_no_stage(
        self, window, monkeypatch, line,
    ) -> None:
        _fill(window)
        _line(window, monkeypatch, **line)
        assert window.exports.stage_of(SCAN) is None

    @pytest.mark.parametrize("analysed, reported, described", [
        (None, SCAN, True), (None, SHOWN_A, False),
        (SHOWN_A, SHOWN_A, True), (SHOWN_A, SCAN, False),
        (SHOWN_B, SHOWN_A, False),
        # a model stands for the series it was fitted to
        (MODEL, SHOWN_A, True), (MODEL, SCAN, False),
        # a series that is not on the plot: the analysis takes the scan
        (99, SCAN, True), (99, SHOWN_A, False),
    ])
    def test_the_stage_belongs_to_the_series_it_was_computed_on(
        self, window, monkeypatch, analysed, reported, described,
    ) -> None:
        _fill(window)
        _line(window, monkeypatch, series=analysed)
        assert (window.exports.stage_of(reported) is not None) == described

    def test_the_second_tube_of_a_pair_is_named(
        self, window, monkeypatch,
    ) -> None:
        _fill(window)
        _line(window, monkeypatch, circuit=CIRCUIT_PP, pp_matched=False,
              pp_tube_b_sid=SHOWN_B)
        # by what the lists call it: the name alone is free text
        assert window.exports.stage_of(SCAN).tube_b == "T2 · file B"

    def test_a_single_tube_has_no_second_whatever_the_pair_was(
        self, window, monkeypatch,
    ) -> None:
        """The second tube of a pair stays chosen behind another circuit."""
        _fill(window)
        _line(window, monkeypatch, circuit=CIRCUIT_SE, pp_matched=False,
              pp_tube_b_sid=SHOWN_B)
        assert window.exports.stage_of(SCAN).tube_b == ""

    def test_a_pair_of_two_alike_names_no_second_tube(
        self, window, monkeypatch,
    ) -> None:
        _fill(window)
        _line(window, monkeypatch, pp_matched=True, pp_tube_b_sid=SHOWN_B)
        assert window.exports.stage_of(SCAN).tube_b == ""

    @pytest.mark.parametrize("sid", [SCAN, SHOWN_B])
    def test_the_export_is_given_the_stage_of_its_series(
        self, window, monkeypatch, sid,
    ) -> None:
        _fill(window)
        _choose(window, sid)
        asked: List[int] = []
        described = object()
        monkeypatch.setattr(
            window.exports, "stage_of",
            lambda series: asked.append(series) or described)
        sent = _exported(window, monkeypatch)
        assert sent["stage"] is described
        assert asked == [sid]
        assert sent["without_stage"] == window.exports.without_the_line

    def test_the_line_is_taken_off_and_put_back(
        self, window, monkeypatch,
    ) -> None:
        _line(window, monkeypatch)
        calls = window.working_line.set_visible
        with window.exports.without_the_line():
            assert [c.args for c in calls.call_args_list] == [(False,)]
        assert [c.args for c in calls.call_args_list] == [(False,), (True,)]

    def test_the_line_is_put_back_when_the_pictures_fail(
        self, window, monkeypatch,
    ) -> None:
        _line(window, monkeypatch)
        with pytest.raises(RuntimeError):
            with window.exports.without_the_line():
                raise RuntimeError("no picture")
        assert window.working_line.set_visible.call_args_list[-1].args == (
            True,)

    def test_a_line_that_is_not_shown_is_left_alone(
        self, window, monkeypatch,
    ) -> None:
        _line(window, monkeypatch, shown=False)
        with window.exports.without_the_line():
            pass
        window.working_line.set_visible.assert_not_called()

    def test_the_real_line_goes_and_comes_back(self, window) -> None:
        window.load_line_cb.setChecked(True)
        line = window.working_line
        assert line.shown
        with window.exports.without_the_line():
            assert not line.shown
        assert line.shown
        window.load_line_cb.setChecked(False)
        assert not line.shown and line.view is line._view


class TestTheCsvFileIsOfItsMeasurement:
    """The file went out under the tube of the selector, the ID and the date
    of the lamp panel and the S/R/K that stood in the window — all of the
    next run; a triode chosen for it took the screen columns away."""

    @staticmethod
    def _sent(window, monkeypatch) -> Dict:
        one, many = MagicMock(), MagicMock()
        monkeypatch.setattr("app.plots_export.export_csv", one)
        monkeypatch.setattr("app.plots_export.export_csv_multi", many)
        window.exports.csv()
        assert one.call_count + many.call_count == 1
        return (one if one.called else many).call_args.kwargs

    @staticmethod
    def _next_run(window, tube: str) -> None:
        window.lamp_combo.setCurrentIndex(window.lamp_combo.findText(tube))
        assert window.lamp_combo.currentText() == tube
        window.lamp_panel.lamp_id_edit.setText("NEXT")
        window.lamp_panel.mfg_date_cb.setChecked(True)
        window.measurement_name_edit.setText("the next")
        window.srk.srk_results = [{"s": 99.0, "r": 1.0, "k": 99.0}]
        window.records.srk_of_the_scan = window.srk.srk_results

    @pytest.mark.parametrize("mode, chosen, triode", [
        (TOPOLOGY_PENTODE, "ECC83", False), (TOPOLOGY_TRIODE, "EL84", True)])
    def test_the_scan(self, window, monkeypatch, mode, chosen, triode) -> None:
        _fill(window, model=False)
        window.plot_mgr.scan_mode = mode
        self._next_run(window, chosen)
        sent = self._sent(window, monkeypatch)
        assert sent["points"] == _points(SCAN, 3)
        assert {key: sent[key] for key in (
            "tube_type", "lamp_id", "name", "mfg_date", "timestamp", "is_triode")} == {
                "tube_type": "ECC82", "lamp_id": "S7", "name": "the scan",
                "mfg_date": "1959-02", "timestamp": "2026-11-28T10:00:00",
                "is_triode": triode}
        assert sent["srk"] == SCAN_META["srk"]

    def test_the_s_r_k_measured_after_the_scan_are_of_it(
            self, window, monkeypatch) -> None:
        _fill(window, model=False)
        window.srk.srk_results = [{"s": 3.0, "r": 8.0, "k": 24.0},
                                  {"s": 4.0, "r": 10.0, "k": 40.0}]
        # (R of the mean slope over the anode, K = S x R)
        assert self._sent(window, monkeypatch)["srk"] == pytest.approx({
            "s": 3.5, "r": 2.0 / (1.0 / 8.0 + 1.0 / 10.0), "k": 3.5 * 2.0 / (1.0 / 8.0 + 1.0 / 10.0)})

    def test_a_scan_that_goes_on_is_of_the_lamp_on_the_panel(
            self, window, monkeypatch) -> None:
        _fill(window, model=False)
        self._next_run(window, "EL84")
        window.records.scan = None
        sent = self._sent(window, monkeypatch)
        assert (sent["lamp_id"], sent["name"], sent["timestamp"]) == (
            "NEXT", "the next", "")
        assert sent["mfg_date"] == window.lamp_panel.mfg_date() != ""

    def test_the_measurements_shown_go_each_under_its_own(
            self, window, monkeypatch) -> None:
        _fill(window, scan=False, model=False)
        self._next_run(window, "ECC83")
        sent = self._sent(window, monkeypatch)
        told = [tuple(entry[key] for key in (
            "lamp_type", "lamp_id", "name", "timestamp", "mfg_date"))
            for entry in sent["entries"]]
        assert told == [
            ("EL84", "E1", "file A", META_A["timestamp"], "1968-04"),
            ("6N6P", "T2", "file B", META_B["timestamp"], "")]
        assert [len(entry["points"]) for entry in sent["entries"]] == [4, 5]
        assert [entry["data"]["srk"]["s"] for entry in sent["entries"]] == [11.2, 2.1]
        assert sent["is_triode"] is False           # one of them has a screen

    @pytest.mark.parametrize("matrix", [False, True])
    def test_the_file_says_so(self, window, monkeypatch, tmp_path, matrix) -> None:
        """Through the real writer, of one measurement shown."""
        import app.export_manager as export_manager

        _fill(window, scan=False, model=False)
        window.plot_mgr.points = [p for p in window.plot_mgr.points
                                  if p["series_id"] == SHOWN_A]
        self._next_run(window, "ECC83")

        def accept(dialog) -> object:
            dialog.rb_matrix.setChecked(matrix)
            return dialog.DialogCode.Accepted

        monkeypatch.setattr(export_manager.CsvOptionsDialog, "exec", accept)
        monkeypatch.setattr(QFileDialog, "getSaveFileName",
                            lambda *a, **k: (str(tmp_path / "file"), ""))
        for kind in ("information", "critical"):
            monkeypatch.setattr(QMessageBox, kind, lambda *a, **k: None)
        window.exports.csv()
        lines = (tmp_path / "file.csv").read_text("utf-8").splitlines()
        assert "# Tube: EL84  ID: E1  Name: file A" in lines
        assert f"# Date: {META_A['timestamp']}" in lines
        assert "# Manufactured: 1968-04" in lines
        if matrix:
            assert any(line.startswith("Ug1=") for line in lines)
            return
        assert "# Ug1 set: -12.3 V by 1 V" in lines
        assert "# S: 11.20 mA/V" in lines
        assert lines[[line.startswith("Ua") for line in lines].index(True)].split(
            ";")[:4] == ["Ua", "Ug1", "Ug2", "Ia"]


class TestTheMeasurementsOfOneFileHaveDifferentNames:
    """A name is free text: the rows of the two sections of one lamp, both
    "scan", could not be told apart in the file."""

    @staticmethod
    def _entry(name: str, section: Optional[int], count: int = 2, *,
               lamp: str = "L2", tube: str = "ECC82") -> Dict:
        return {"lamp_type": tube, "lamp_id": lamp, "name": name,
                "timestamp": "2026-11-17T13:03:57", "points": _points(0, count),
                "data": {"scan": {"an": section}} if section else {}}

    @pytest.mark.parametrize("given, told", [
        ([("scan", 1), ("scan", 2)], ["scan · 1", "scan · 2"]),
        ([("scan", 1), ("scan", 1)], ["scan", "scan (2)"]),
        ([("scan", None), ("cold", None)], ["scan", "cold"]),
        ([("", None), ("", None)], ["#1", "#2"]),
    ])
    def test_told_by_the_section_then_by_the_turn(self, given, told) -> None:
        entries = [self._entry(name, section) for name, section in given]
        before = copy.deepcopy(entries)
        assert [entry["name"] for entry in named_apart(entries)] == told
        assert entries == before

    def test_two_lamps_keep_the_name_they_share(self) -> None:
        """The file gives the type and the ID beside it: "(2)" read as a
        second run of the first lamp."""
        entries = [self._entry("scan", 1), self._entry("scan", 1, lamp="L3"),
                   self._entry("scan", 2), self._entry("scan", 1, tube="ECC83"),
                   self._entry("scan", 1, lamp="L3")]
        assert [entry["name"] for entry in named_apart(entries)] == [
            "scan · 1", "scan", "scan · 2", "scan", "scan (2)"]

    @staticmethod
    def _files(monkeypatch, folder: Path, entries: List[Dict], *, separate: bool,
               matrix: bool) -> Dict[str, List[str]]:
        """The lines of each file the entries are exported to."""
        import app.export_manager as export_manager

        def accept(dialog) -> object:
            (dialog.rb_separate if separate else dialog.rb_single_file).setChecked(True)
            dialog.rb_matrix.setChecked(matrix)
            return dialog.DialogCode.Accepted

        monkeypatch.setattr(export_manager.CsvOptionsDialog, "exec", accept)
        monkeypatch.setattr(QFileDialog, "getSaveFileName",
                            lambda *a, **k: (str(folder / "both.csv"), ""))
        monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                            lambda *a, **k: str(folder))
        for kind in ("information", "critical"):
            monkeypatch.setattr(QMessageBox, kind, lambda *a, **k: None)
        export_manager.export_csv_multi(None, entries, is_triode=True)
        return {path.name: path.read_text("utf-8").splitlines()
                for path in sorted(folder.glob("*.csv"))}

    @pytest.mark.parametrize("matrix", [False, True])
    @pytest.mark.parametrize("separate", [False, True])
    def test_in_the_files(self, qapp, monkeypatch, tmp_path, separate, matrix) -> None:
        files = self._files(monkeypatch, tmp_path, [
            self._entry("scan", 1), self._entry("scan", 2, count=3)],
            separate=separate, matrix=matrix)
        lines = [line for of_one in files.values() for line in of_one]
        in_headers = [line.split("Name: ")[1] for line in lines if "Name: " in line]
        in_rows = [line.split(";")[0] for line in lines if ";ECC82;" in line]
        assert (in_headers, in_rows) == (
            (["scan · 1", "scan · 2"], []) if separate or matrix
            else ([], ["scan · 1"] * 2 + ["scan · 2"] * 3))

    @pytest.mark.parametrize("matrix", [False, True])
    @pytest.mark.parametrize("separate", [False, True])
    def test_a_tube_of_no_known_type_is_told_by_the_rest(
            self, qapp, monkeypatch, tmp_path, separate, matrix) -> None:
        """A file of its own said the tube was an "unknown", and took it for
        the type when it was read back; the common one said nothing of it."""
        without = {name: value for name, value in self._entry("scan", None).items()
                   if name != "lamp_type"}
        files = self._files(monkeypatch, tmp_path, [without, self._entry("cold", None)],
                            separate=separate, matrix=matrix)
        assert list(files) == (["ECC82_L2_cold.csv", "unknown_L2_scan.csv"] if separate
                               else ["both.csv"])
        lines = [line for of_one in files.values() for line in of_one]
        assert not any("unknown" in line for line in lines)
        if separate or matrix:
            assert "# ID: L2  Name: scan" in lines

    def test_the_window_gives_the_section_of_each(self, window, monkeypatch) -> None:
        _fill(window, scan=False, model=False)
        for sid, section in ((SHOWN_A, 1), (SHOWN_B, 2)):
            record = window.plot_mgr.series_meta[sid]
            window.plot_mgr.series_meta[sid] = dict(record, name="scan", scan={"an": section})
        window.plot_mgr.points = [dict(point, lamp_type="ECC82", lamp_id="L2")
                                  for point in window.plot_mgr.points]
        sent = TestTheCsvFileIsOfItsMeasurement._sent(window, monkeypatch)
        assert [entry["name"] for entry in named_apart(sent["entries"])] == [
            "scan · 1", "scan · 2"]


class TestTheSectionOfADoubleTubeIsNamed:
    """Both sections carry one type and one lamp ID: two reports of one
    ECC83 had one heading."""

    @staticmethod
    def _title(card: Optional[LampConfig], record: Optional[Dict], **more: object) -> str:
        return build_report_lines("T", "L1", card, scan_meta=record, **more)[0][1]

    @staticmethod
    def _card(anodes: int) -> LampConfig:
        return dataclasses.replace(_lamp(), anodes=anodes)

    @pytest.mark.parametrize("anodes, record, said", [
        (2, {"scan": {"an": 1}}, "section 1"),
        (2, {"scan": {"an": 2}}, "section 2"),
        (2, {"conditions": {"an": 2}}, "section 2"),
        (1, {"scan": {"an": 1}}, ""),           # it has no other
        (2, {"scan": {}}, ""), (2, None, ""), (2, {"scan": None}, ""),
        (None, {"scan": {"an": 2}}, "section 2"),
        (None, {"scan": {"an": 1}}, ""),        # an unknown tube may have one
    ])
    def test_in_the_title(self, anodes, record, said) -> None:
        card = None if anodes is None else self._card(anodes)
        title = self._title(card, record, mode=TOPOLOGY_TRIODE)
        named = " · ".join(part for part in ("T", "L1", said, TOPOLOGY_TRIODE) if part)
        assert title == f"Tube Test Report: {named}"

    @pytest.mark.parametrize("locale", available_locales())
    def test_in_every_language(self, locale) -> None:
        title = self._title(self._card(2), {"scan": {"an": 2}}, tr=translator_for(locale))
        assert "2" in title.split("L1")[1]
        assert "%{" not in title and "report.Section" not in title

    def test_the_window_gives_the_record_of_the_series(self, window, monkeypatch) -> None:
        """Both documents of the window: of the measurement and of the stage."""
        _fill(window)
        records = {SCAN: dict(SCAN_META, scan={"an": 2}),
                   SHOWN_B: dict(META_B, scan={"an": 1})}
        window.records.scan = records[SCAN]
        window.plot_mgr.series_meta[SHOWN_B] = records[SHOWN_B]
        for sid, section in ((SCAN, 2), (SHOWN_B, 1)):
            _choose(window, sid)
            assert _exported(window, monkeypatch)["scan_meta"] is records[sid]
            said = t("report.Section", an=section)
            assert said in window.amplifier.report.title(AmpParams(series_id=sid))
        # an EL84 has one
        window.plot_mgr.series_meta[SHOWN_A] = dict(META_A, scan={"an": 1})
        assert t("report.Section", an=1) not in window.amplifier.report.title(
            AmpParams(series_id=SHOWN_A))


class TestTheAmplifierListsNameASeriesAsTheOthersDo:
    """Two measurements under one free name were two equal lines to make a
    pair of, and the report called the second tube of the pair "scan"."""

    def _two_scans_of_one_lamp(self, window) -> None:
        plots = window.plot_mgr
        shown = [point for sid, section in ((SHOWN_A, 1), (SHOWN_B, 2))
                 for point in _points(sid, 4, lamp_type="ECC82", lamp_id="L2", **{
                     RUN_MODE_KEY: TOPOLOGY_TRIODE, RUN_SECTION_KEY: section})]
        plots.points = list(shown)
        window._on_compare_show_main_plot(
            shown, {SHOWN_A: "scan", SHOWN_B: "scan"}, {}, {}, {})
        plots.render_all()

    @staticmethod
    def _lines(combo) -> Dict[int, str]:
        return {combo.itemData(i): combo.itemText(i) for i in range(combo.count())}

    def test_the_lists(self, window) -> None:
        self._two_scans_of_one_lamp(window)
        others = self._lines(window.lamp_calc_combo)
        panel = window.amp_control_panel
        assert self._lines(panel.source_combo) == others
        assert len(set(others.values())) == 2
        second = self._lines(panel.pp_tube_b_combo)
        assert second and second.items() <= others.items()

    def test_the_documents(self, window) -> None:
        self._two_scans_of_one_lamp(window)
        listed = self._lines(window.lamp_calc_combo)
        apart = AmpParams(circuit=CIRCUIT_PP, pp_matched=False,
                          series_id=SHOWN_A, pp_tube_b_sid=SHOWN_B)
        assert window.amplifier.stage.data_label(apart) == listed[SHOWN_A]
        assert window.amplifier.stage.name_of_tube_b(apart) == listed[SHOWN_B]
        assert window.amplifier.report.title(apart).endswith(f" + {listed[SHOWN_B]}")

    def test_the_scan_is_named_by_every_place_in_its_words(self, window) -> None:
        _fill(window)
        assert window.plot_mgr.series_name(SCAN) == ""
        assert window.plot_mgr.series_name(SHOWN_B) == "T2 · file B"
        assert window.amplifier.stage.data_label(AmpParams(series_id=SCAN)) == t(
            "report.Amp_data_current")


def _lamp() -> LampConfig:
    """A pentode whose card gives no values of the triode connection."""
    return LampConfig(
        tube_type="PEN", socket="B", anodes=1, warmup_s=60,
        topology=TOPOLOGY_PENTODE, uh=6.3, ih=0.76, ug1=-2.0, ua=100.0,
        ia=5.0, ug2=250.0, ig2=1.0, s=11.0, r=40.0, k=19.0,
        ranges={}, limits={})


class TestTheStageInTheExport:
    """The exporter prints the stage only when the report describes it,
    and takes the pictures without the working line otherwise."""

    @staticmethod
    def _export(monkeypatch, tmp_path, *, sections: str,
                stage: Optional[ReportStage], lamp=None,
                mode: Optional[str] = None) -> Dict:
        import app.exports.pdf as pdf

        events: List[str] = []
        sent: Dict = {"events": events}

        @contextmanager
        def bare() -> Iterator[None]:
            events.append("line off")
            try:
                yield
            finally:
                events.append("line back")

        @contextmanager
        def alone() -> Iterator[None]:
            events.append("series alone")
            try:
                yield
            finally:
                events.append("all series")

        monkeypatch.setattr(
            pdf, "render_plot_pixmap",
            lambda widget: events.append("picture") or MagicMock())
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName",
            lambda *a, **k: (str(tmp_path / "r.pdf"), ""))
        monkeypatch.setattr("app.report.generate_pdf_report",
                            lambda **kwargs: sent.update(kwargs))
        for kind in ("information", "critical"):
            monkeypatch.setattr(QMessageBox, kind, lambda *a, **k: None)
        scored: List[Optional[str]] = []
        real = pdf.compute_quality

        def score(points, lamp_config, srk=None, mode=None):
            scored.append(mode)
            return real(points, lamp_config, srk, mode=mode)

        monkeypatch.setattr(pdf, "compute_quality", score)
        sent["scored"] = scored
        pdf.export_pdf(
            parent=None, points=_points(SCAN, 3), tube_type="PEN",
            lamp_id="X", lamp=lamp, srk_results=[],
            plot_widget=MagicMock(), one_series=alone,
            config=AppConfig(report_ask=False, report_sections=sections),
            mode=mode, stage=stage, without_stage=bare)
        return sent

    STAGE = ReportStage(params=AmpParams(), figures=dict(FIGURES))

    def test_a_described_stage_is_printed_with_its_line(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        sent = self._export(monkeypatch, tmp_path, stage=self.STAGE,
                            sections="distortion,plot_curves")
        assert sent["stage"] is self.STAGE
        assert sent["events"] == ["series alone", "picture", "all series"]

    def test_a_stage_the_report_leaves_out_has_no_line_on_the_picture(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        sent = self._export(monkeypatch, tmp_path, stage=self.STAGE,
                            sections="plot_curves")
        assert sent["stage"] is None
        # the line goes before the series is drawn alone and comes back
        # after the plots are drawn as they were
        assert sent["events"] == [
            "line off", "series alone", "picture", "all series",
            "line back"]

    def test_a_line_of_another_stage_is_not_on_the_picture(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        sent = self._export(monkeypatch, tmp_path, stage=None,
                            sections="distortion,plot_curves")
        assert sent["stage"] is None
        assert "distortion" not in sent["sections"]
        assert sent["events"][0] == "line off"
        assert sent["events"][-1] == "line back"

    @pytest.mark.parametrize("stage, reason", [
        (STAGE, ""), (None, "report.Na_no_analysis"),
    ])
    def test_the_dialog_is_told_whether_there_is_a_stage(
        self, qapp, monkeypatch, stage, reason,
    ) -> None:
        import app.exports.pdf as pdf
        import app.report_options_dialog as options

        told: Dict = {}

        def ask(parent, available, config, **kwargs):
            told.update(available)

        monkeypatch.setattr(options, "ask_report_options", ask)
        pdf.export_pdf(
            parent=None, points=_points(SCAN, 3), tube_type="PEN",
            lamp_id="X", lamp=None, srk_results=[],
            plot_widget=MagicMock(), config=AppConfig(), stage=stage)
        assert told["distortion"] == reason

    @pytest.mark.parametrize("mode", [
        TOPOLOGY_PENTODE, TOPOLOGY_TRIODE_CONNECTED])
    def test_the_tube_is_scored_in_the_mode_it_was_measured_in(
        self, qapp, tmp_path, monkeypatch, mode,
    ) -> None:
        sent = self._export(monkeypatch, tmp_path, stage=None,
                            sections="quality", lamp=_lamp(), mode=mode)
        assert sent["scored"] == [mode]
        assert sent["mode"] == mode
        # a card without the values of the triode connection: the
        # pentode is compared, the tied one is not
        assert sent["quality"].no_nominal == (
            mode == TOPOLOGY_TRIODE_CONNECTED)

    def test_a_tube_the_program_does_not_know_is_not_scored(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        sent = self._export(monkeypatch, tmp_path, stage=None,
                            sections="plot_curves", lamp=None,
                            mode=TOPOLOGY_PENTODE)
        assert sent["scored"] == [] and sent["quality"] is None


class TestTheQualityLabelOfAMode:

    POINTS = [{"ua": 100.0, "ug1": -2.0, "ug2": 250.0, "ia": 4.5,
               "ig2": 0.9}]

    def test_a_pentode_scan_gets_its_verdict(self, window) -> None:
        window._update_quality_label(self.POINTS, _lamp(), None,
                                     mode=TOPOLOGY_PENTODE)
        assert window.quality_label.text() != ""

    def test_a_tied_scan_is_not_read_against_the_pentode_values(
        self, window,
    ) -> None:
        window._update_quality_label(self.POINTS, _lamp(), None,
                                     mode=TOPOLOGY_PENTODE)
        # the same tube with its screen on the anode
        tied = [dict(point, ug2=point["ua"]) for point in self.POINTS]
        window._update_quality_label(tied, _lamp(), None,
                                     mode=TOPOLOGY_TRIODE_CONNECTED)
        assert window.quality_label.text() == ""

    @pytest.mark.parametrize("mode", [
        TOPOLOGY_PENTODE, TOPOLOGY_TRIODE_CONNECTED])
    def test_the_saved_measurement_is_scored_in_its_own_mode(
        self, window, monkeypatch, mode,
    ) -> None:
        monkeypatch.setattr("app.main_window_scan.save_with_recovery",
                            lambda *a, **k: None)
        window.lamp_combo.setCurrentText("EL84")
        window.compare_tab = MagicMock()
        window.plot_mgr = MagicMock()
        window._scan_summary = None
        scored = MagicMock()
        monkeypatch.setattr(window, "_update_quality_label", scored)
        measurement = {"tube_type": "EL84", "lamp_id": "L1", "name": "n",
                       "timestamp": "2026-11-28T10:00:00",
                       "points": self.POINTS, "srk": None,
                       "scan": {"ug2_mode": mode}}
        window._save_and_display_measurement(measurement, self.POINTS)
        assert scored.call_args.kwargs == {"mode": mode, "measured_on": ("EL84", "L1")}
        # ... and not beside a tube chosen while it ran
        scored.reset_mock()
        window.lamp_combo.blockSignals(True)
        window.lamp_combo.setCurrentText("KT88")
        window.quality_label.setText("left over")
        window._save_and_display_measurement(measurement, self.POINTS)
        scored.assert_not_called()
        assert window.quality_label.text() == ""


class TestTheZoneOfSrkResults:
    """The controller remembers the zone its results were taken in: a
    report printing them names that zone, not the one set by now."""

    @staticmethod
    def _controller(monkeypatch):
        import app.srk_widget as srk_widget

        class Worker:
            def __init__(self, *args: object, **kwargs: object) -> None:
                self.progress = MagicMock()
                self.finished_result = MagicMock()
                self.failed = MagicMock()
                self.stopped = MagicMock()

            def start(self) -> None:
                pass

        monkeypatch.setattr(srk_widget, "SrkWorker", Worker)
        monkeypatch.setattr(srk_widget.SrkController, "build_settings",
                            staticmethod(lambda *a, **k: MagicMock()))
        return srk_widget.SrkController()

    ZONE = {"ua_min": 100.0, "ua_max": 120.0, "ug1_min": -3.0,
            "ug1_max": -1.0, "ug2": 200.0}
    RESULTS = [{"s": 4.0, "r": 8.0, "k": 32.0, "points": []}]

    def test_a_run_of_their_own_remembers_its_zone(
        self, qapp, monkeypatch,
    ) -> None:
        controller = self._controller(monkeypatch)
        zone = dict(self.ZONE)
        client = MagicMock()
        client.is_open.return_value = True
        controller.measure(client, zone, MagicMock(), MagicMock(),
                           False, 0.0, 1)
        zone["ua_min"] = 999.0          # the panel moves on
        assert controller.results_zone is None
        controller._on_finished(self.RESULTS)
        assert controller.results_zone == self.ZONE

    def test_a_run_after_a_scan_remembers_its_zone(
        self, qapp, monkeypatch,
    ) -> None:
        controller = self._controller(monkeypatch)
        controller.measure_after_scan(
            MagicMock(), dict(self.ZONE), MagicMock(), MagicMock(),
            False, 0.0, 1, pending_points=[], pending_meta={})
        controller._on_finished(self.RESULTS)
        assert controller.results_zone == self.ZONE

    def test_the_method_of_a_record_is_named_by_its_constant(
        self, qapp, monkeypatch,
    ) -> None:
        controller = self._controller(monkeypatch)
        ready: List[Dict] = []
        controller.measurement_ready.connect(
            lambda measurement, points: ready.append(measurement))
        controller.measure_after_scan(
            MagicMock(), dict(self.ZONE), MagicMock(), MagicMock(),
            False, 0.0, 1, pending_points=[{"ua": 1.0}], pending_meta={})
        controller._on_finished(self.RESULTS)
        assert [m["srk_method"] for m in ready] == [SRK_METHOD_MEASURED]
        controller.compute_from_scan(
            [{"ua": 110.0, "ug1": -2.0, "ug2": 200.0, "ia": 5.0}],
            dict(self.ZONE), {})
        assert ready[-1]["srk_method"] == SRK_METHOD_COMPUTED
