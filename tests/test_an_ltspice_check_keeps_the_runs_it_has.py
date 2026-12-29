"""An LTspice check keeps the runs that worked, cleans up after those that did
not, and says what became of them in words.

One run of a sweep that failed took the finished ones with it; the run that was
stopped left its waveforms behind, tens of megabytes a check; the table took
the last run there was for the stage; and what was wrong stood in it as a word
of the code, whatever the language.
"""

from __future__ import annotations

import re
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pytest
from PySide6.QtWidgets import QMessageBox

import lm19.ltspice_verify as ltspice_verify
from app.amp_report_pdf import build_verify_table_html
from app.main_window import MainWindow
from app.workers import AmpVerifyWorker
from i18n_setup import available_locales, locale_override, t
from lm19.amplifier.constants import (
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT,
    IMD_A1_FRACTION,
    IMD_A2_FRACTION,
    IMD_F1_HZ,
    IMD_F2_HZ,
)
from lm19.constants import TOPOLOGY_TRIODE
from lm19.label_formats import warned
from lm19.ltspice_raw import parse_raw
from lm19.ltspice_verify import (
    LtspiceVerifyError,
    VERIFY_ERR_TIMED_OUT,
    VERIFY_ERROR_CODES,
    VERIFY_F0_HZ,
    VERIFY_STEP_IMD,
    VERIFY_STEP_MODEL,
    VERIFY_STEP_RUN,
    VERIFY_WARN_CANCELLED,
    VERIFY_WARN_NOT_SETTLED,
    VERIFY_WARN_OUTLIVED,
    VERIFY_WARN_RUN_FAILED,
    VERIFY_WARNING_CODES,
    VerifyRequest,
    VerifyResult,
    run_verification,
)
from lm19.tube_model_base import MODEL_WARN_NO_IG2
from lm19.tube_sim import load_model, quick_triode

HALF_SWING = 4.0
SHARES = (25, 50, 75, 100)      # per cent of it a sweep is run at
SOVIET_6N8S = "6" + chr(0x41D) + "8" + chr(0x421)
SECONDS = "120"
_SINE = re.compile(r"SINE\(\S+ (\S+) ")


def _raw(columns: Dict[str, np.ndarray]) -> bytes:
    """A ``.raw`` file as LTspice writes it."""
    names = list(columns)
    head = (f"Title: * a check\nNo. Variables: {len(names)}\n"
            f"No. Points: {len(columns[names[0]])}\nVariables:\n"
            + "".join(f"\t{i}\t{name}\tvoltage\n" for i, name in enumerate(names))
            + "Binary:\n")
    rows = np.rec.fromarrays(
        list(columns.values()),
        dtype=[(f"c{i}", "<f8" if i == 0 else "<f4") for i in range(len(names))])
    return head.encode("utf-16-le") + rows.tobytes()


def _log(amplitude: float) -> str:
    """Its log of a stage whose distortion, %, is its drive, V."""
    share = amplitude / 100.0
    return ("Harmonic\tFrequency\tFourier\tNormalized\n"
            f"    1   \t 1.000e+03\t {10.0 * amplitude:.3e}\t 1.000e+00\t 0.0\t 0.0\n"
            f"    2   \t 2.000e+03\t 1.000e+00\t {share:.3e}\t 0.0\t 0.0\n"
            f"Total Harmonic Distortion:   {amplitude:.6f}%\n")


class _Ltspice:
    """LTspice as the check drives it: the waveform and the log of a run
    beside its netlist — or a failure, with the waveform it had written."""

    def __init__(self, fails: Optional[Dict[str, Callable[[], Exception]]] = None,
                 ) -> None:
        self.fails = fails or {}
        self.ran: List[str] = []

    def __call__(self, cir: Path, *, exe: str, stop: Optional[Callable[[], bool]],
                 ) -> None:
        self.ran.append(cir.stem)
        amplitude = float(_SINE.search(cir.read_text(encoding="utf-8")).group(1))
        time_s = np.arange(0.0, 8.0 / IMD_F1_HZ, 1.0 / (IMD_F2_HZ * 40.0))
        tones = (IMD_A1_FRACTION * np.sin(2 * np.pi * IMD_F1_HZ * time_s)
                 + IMD_A2_FRACTION * np.sin(2 * np.pi * IMD_F2_HZ * time_s))
        cir.with_suffix(".raw").write_bytes(_raw({
            "time": time_s, "V(out)": tones + 0.05 * tones ** 2,
            "Ix(x1:A)": np.full_like(time_s, 0.003)}))
        if cir.stem in self.fails:
            raise self.fails[cir.stem]()
        cir.with_suffix(".log").write_text(_log(amplitude), encoding="cp1252")


class _ComesSlowly(_Ltspice):
    """... of a stage behind a transformer that comes to its mean current after
    ``cycles``: till then a direct voltage stands across the load."""

    def __init__(self, cycles: float) -> None:
        super().__init__()
        self.cycles, self.waited = cycles, []

    def __call__(self, cir: Path, *, exe: str, stop: Optional[Callable[[], bool]],
                 ) -> None:
        super().__call__(cir, exe=exe, stop=stop)
        starts_at = re.search(r"\.tran 0 \S+ (\S+)", cir.read_text(encoding="utf-8"))
        self.waited.append(round(float(starts_at.group(1)) * VERIFY_F0_HZ))
        time_s = np.linspace(0.0, 5.0 / VERIFY_F0_HZ, 50)
        cir.with_suffix(".raw").write_bytes(_raw({
            "time": time_s,
            "V(out)": np.full_like(time_s, 0.0 if self.waited[-1] >= self.cycles else 1.0),
            "Ix(x1:A)": np.full_like(time_s, 0.003)}))


def _timed_out() -> Exception:
    return LtspiceVerifyError(f"LTspice timed out after {SECONDS}s",
                              VERIFY_ERR_TIMED_OUT, seconds=SECONDS)


def _why_timed_out() -> str:
    """... in the language there is now."""
    return t(f"report.Verify_err_{VERIFY_ERR_TIMED_OUT}", seconds=SECONDS)


def _request(**more: object) -> VerifyRequest:
    return VerifyRequest(**{**dict(
        circuit=CIRCUIT_SE, tube_type="12AU7", topology=TOPOLOGY_TRIODE, points=[],
        ub=250.0, ra_kohm=47.0, ug1_bias=-6.0, half_swing=HALF_SWING,
        amp_sweep=True, imd=True, model=load_model("12AU7")), **more})


@pytest.fixture
def check(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
          ) -> Callable[..., VerifyResult]:
    """``check(ltspice, stop=…, **request)`` — a check by that LTspice, in the
    folder ``tmp_path / "check"``."""
    def run(ltspice: _Ltspice, stop: Optional[Callable[[], bool]] = None,
            **more: object) -> VerifyResult:
        monkeypatch.setattr(ltspice_verify, "_run_ltspice_batch", ltspice)
        return run_verification(_request(**more), workdir=str(tmp_path / "check"),
                                ltspice_exe=sys.executable, stop=stop)
    return run


def _swings(result: VerifyResult) -> List[float]:
    return [round(100.0 * run.half_swing / HALF_SWING) for run in result.runs]


# ── the runs ──────────────────────────────────────────────────────────

class TestARunThatFails:

    def test_nothing_failed(self, check: Callable[..., VerifyResult]) -> None:
        result = check(_Ltspice())
        assert _swings(result) == list(SHARES) and result.warnings == []
        assert result.stage_run.thd_pct == pytest.approx(HALF_SWING)
        assert result.imd["imd2"] > 0

    def test_the_two_tones_are_those_of_the_analysis(
            self, check: Callable[..., VerifyResult], tmp_path: Path) -> None:
        """A slow one, and a fast one a quarter of it."""
        check(_Ltspice())
        netlist = (tmp_path / "check" / "verify_imd.cir").read_text(encoding="utf-8")
        assert {float(hz): float(volts) for volts, hz in re.findall(
            r"SINE\(\S+ (\S+) (\S+)\)", netlist)} == pytest.approx({
                IMD_F1_HZ: IMD_A1_FRACTION * HALF_SWING,
                IMD_F2_HZ: IMD_A2_FRACTION * HALF_SWING})

    @pytest.mark.parametrize("cycles, waited, settled", [
        (10, [60], True), (200, [60, 240], True), (1e6, [60, 240, 960], False)])
    def test_one_not_at_its_mean_current_yet_is_run_again_longer(
            self, check: Callable[..., VerifyResult], cycles: float,
            waited: List[int], settled: bool) -> None:
        ltspice = _ComesSlowly(cycles)
        result = check(ltspice, circuit=CIRCUIT_SE_XFMR, amp_sweep=False, imd=False)
        assert ltspice.waited == waited
        assert len(result.runs) == 1
        assert result.warnings == ([] if settled else [
            {"code": VERIFY_WARN_NOT_SETTLED, "share": 100}])

    @pytest.mark.parametrize("done", [2, 4])
    def test_none_begins_once_the_check_is_stopped(
            self, check: Callable[..., VerifyResult], done: int) -> None:
        """Between two runs of the sweep, and before that of the two tones."""
        ltspice = _Ltspice()
        result = check(ltspice, stop=lambda: len(ltspice.ran) >= done)
        assert ltspice.ran == [f"verify_run{i}" for i in range(done)]
        assert _swings(result) == list(SHARES)[:done] and result.imd is None
        assert result.warnings == [{"code": VERIFY_WARN_CANCELLED}]

    @pytest.mark.parametrize("failed", [1, 2, 3])
    def test_the_others_stay(self, check: Callable[..., VerifyResult],
                             failed: int) -> None:
        result = check(_Ltspice({f"verify_run{failed}": _timed_out}))
        assert _swings(result) == [s for i, s in enumerate(SHARES) if i != failed]
        assert result.imd is not None
        (warning,) = result.warnings
        assert warning["share"] == SHARES[failed]
        assert (result.stage_run is None) == (SHARES[failed] == 100)

    def test_a_log_that_cannot_be_read_is_a_failure_too(
            self, check: Callable[..., VerifyResult],
            monkeypatch: pytest.MonkeyPatch) -> None:
        real = ltspice_verify.read_ltspice_log

        def read(path: Path) -> str:
            if path.stem == "verify_run2":
                raise PermissionError(13, "held by another program")
            return real(path)

        monkeypatch.setattr(ltspice_verify, "read_ltspice_log", read)
        assert _swings(check(_Ltspice())) == [25, 50, 100]

    def test_the_two_tones_failing_leave_the_runs(
            self, check: Callable[..., VerifyResult]) -> None:
        result = check(_Ltspice({"verify_imd": _timed_out}))
        assert _swings(result) == list(SHARES) and result.imd is None
        assert len(result.warnings) == 1

    def test_with_none_finished_it_is_the_failure_of_the_check(
            self, check: Callable[..., VerifyResult]) -> None:
        ltspice = _Ltspice({"verify_run0": _timed_out})
        with pytest.raises(LtspiceVerifyError, match="timed out"):
            check(ltspice)
        assert ltspice.ran == ["verify_run0"], "it does not wait for the others"


class TestATubeNamedInOtherLetters:

    def test_is_simulated_by_the_name_its_model_has(
            self, check: Callable[..., VerifyResult], tmp_path: Path) -> None:
        """The file of the model had the name, the netlist could not be
        written with it, and there was no check of such a tube at all."""
        assert _swings(check(_Ltspice(), tube_type=SOVIET_6N8S)) == list(SHARES)
        made = {suffix: (tmp_path / "check" / name).read_text(encoding="utf-8")
                for suffix, name in ((".sub", "verify_model.sub"), (".cir", "verify_run0.cir"))}
        assert f".SUBCKT {SOVIET_6N8S} " in made[".sub"]
        assert re.search(rf"^X\S* .* {SOVIET_6N8S}\s*$", made[".cir"], re.MULTILINE)


class TestWhatIsLeftInTheFolder:

    @staticmethod
    def _kinds(folder: Path) -> set:
        return {path.suffix for path in folder.iterdir()}

    @pytest.mark.parametrize("ends", ["stopped", "failed", "finished"])
    def test_no_waveforms(self, check: Callable[..., VerifyResult], ends: str,
                          tmp_path: Path) -> None:
        """The netlists and the logs stay for whoever wants to look."""
        ends_by = {"stopped": lambda: ltspice_verify._Cancelled(),
                   "failed": _timed_out}
        ltspice = _Ltspice({"verify_run1": ends_by[ends]} if ends in ends_by else {})
        check(ltspice)
        assert "verify_run1" in ltspice.ran
        left = self._kinds(tmp_path / "check")
        assert ".raw" not in left and {".cir", ".log", ".sub"} <= left

    def test_nor_of_a_check_that_failed_whole(
            self, check: Callable[..., VerifyResult], tmp_path: Path) -> None:
        with pytest.raises(LtspiceVerifyError):
            check(_Ltspice({"verify_run0": _timed_out}))
        assert ".raw" not in self._kinds(tmp_path / "check")


# ── the table ─────────────────────────────────────────────────────────

class TestTheTable:

    def test_the_stage_is_the_run_at_its_drive(
            self, check: Callable[..., VerifyResult]) -> None:
        """One at three quarters of it is another stage."""
        whole = build_verify_table_html(check(_Ltspice()), None)
        assert f"<td>THD, %</td><td>—</td><td>{HALF_SWING:.2f}</td>" in whole
        cut = build_verify_table_html(
            check(_Ltspice({"verify_run3": _timed_out})), None)
        assert "<td>THD, %</td>" not in cut
        # the runs there are stand in the table of the drives
        for share in (25, 50, 75):
            swing = f"{HALF_SWING * share / 100:.2f}"
            assert f"<tr><td>{swing}</td><td>—</td><td>{swing}</td></tr>" in cut

    @pytest.mark.parametrize("locale", available_locales())
    def test_what_became_of_the_check_is_said_in_its_language(
            self, check: Callable[..., VerifyResult], locale: str) -> None:
        stopped = check(_Ltspice({"verify_run1": _timed_out,
                                  "verify_run2": lambda: ltspice_verify._Cancelled(4242)}))
        # ... and what is wrong with the fit of its model stands among it
        stopped.warnings.insert(0, {"code": MODEL_WARN_NO_IG2})
        with locale_override(locale):
            html = build_verify_table_html(stopped, None)
            expected = [
                t(f"model.warn_{MODEL_WARN_NO_IG2}"),
                t(f"report.Verify_warn_{VERIFY_WARN_RUN_FAILED}", share=50,
                  error=_why_timed_out()),
                # (stopped before the run of the stage itself: that is said)
                t("report.Verify_unfinished"),
                t(f"report.Verify_warn_{VERIFY_WARN_OUTLIVED}", pid=4242)]
        for line in expected:
            assert warned(line) in html
            assert "%{" not in line and "report." not in line and "model." not in line
        for code in (*VERIFY_WARNING_CODES, *VERIFY_ERROR_CODES, MODEL_WARN_NO_IG2):
            assert code not in html

    @pytest.mark.parametrize("locale", available_locales())
    def test_every_word_takes_its_figures(self, locale: str) -> None:
        from app.verify_words import verify_warning_text
        reason = {"code": "", "message": "a disk is full"}
        with locale_override(locale):
            for code in VERIFY_WARNING_CODES:
                text = verify_warning_text(
                    {"code": code, "share": 75, "pid": 4242, "reason": reason})
                assert "%{" not in text and code not in text


# ── the window ────────────────────────────────────────────────────────

def _press_the_button_over_a_stage(
        window: MainWindow, monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    monkeypatch.setattr(ltspice_verify, "ltspice_available", lambda exe=None: True)
    window.app_config.ltspice_verify_dir = str(folder)
    panel = window.amp_control_panel
    panel.hd_method_combo.setCurrentIndex(
        panel.hd_method_combo.findData(HD_METHOD_5POINT))
    for spin, value in ((panel.ub_spin, 250.0), (panel.ra_spin, 47.0),
                        (panel.ug1_spin, -6.0), (panel.swing_spin, HALF_SWING)):
        spin.setValue(value)
    window.plot_mgr.points = [{**p, "series_id": 0} for p in quick_triode("12AU7")[1]]
    window.plot_mgr.invalidate_cache()
    window.plot_mgr.render_all()
    panel.verify_sweep_cb.setChecked(True)
    panel.verify_btn.click()


class TestFromTheButton:

    @pytest.fixture
    def panel_of(self, window: MainWindow, monkeypatch: pytest.MonkeyPatch,
                 tmp_path: Path) -> Callable[[_Ltspice], object]:
        """The panel after the button was pressed over a stage, by what
        LTspice does; the thread of the check is that of the test."""
        def press(ltspice: _Ltspice) -> object:
            monkeypatch.setattr(ltspice_verify, "_run_ltspice_batch", ltspice)
            monkeypatch.setattr(AmpVerifyWorker, "start", lambda self: self.run())
            _press_the_button_over_a_stage(window, monkeypatch, tmp_path)
            return window.amp_control_panel
        return press

    @pytest.mark.parametrize("locale", available_locales())
    def test_what_it_is_busy_with_is_said_in_words(
            self, panel_of: Callable[[_Ltspice], object], window: MainWindow,
            locale: str, monkeypatch: pytest.MonkeyPatch) -> None:
        """"fit", "run 1/4" and "imd" stood there in every language."""
        panel, seen = window.amp_control_panel, []
        makes_the_model = ltspice_verify._model_of

        def watched_model(*args: object, **more: object) -> object:
            seen.append(panel.verify_status_label.text())
            return makes_the_model(*args, **more)

        class Watched(_Ltspice):
            def __call__(self, cir: Path, **more: object) -> None:
                seen.append(panel.verify_status_label.text())
                super().__call__(cir, **more)

        monkeypatch.setattr(ltspice_verify, "_model_of", watched_model)
        panel.verify_imd_cb.setChecked(True)
        with locale_override(locale):
            panel_of(Watched())
            steps = [t(f"report.Verify_step_{VERIFY_STEP_MODEL}")] + [
                t(f"report.Verify_step_{VERIFY_STEP_RUN}", n=n + 1, total=len(SHARES))
                for n in range(len(SHARES))] + [t(f"report.Verify_step_{VERIFY_STEP_IMD}")]
            assert seen == [t("report.Verify_running", stage=step) for step in steps]

    def test_the_runs_that_worked_are_shown_with_what_failed(
            self, panel_of: Callable[[_Ltspice], object]) -> None:
        panel = panel_of(_Ltspice({"verify_run1": _timed_out}))
        text = panel.verify_status_label.text()
        assert t(f"report.Verify_warn_{VERIFY_WARN_RUN_FAILED}", share=50,
                 error=_why_timed_out()) in text
        assert t("report.Verify_sweep_title") in text
        assert panel.verify_btn.isEnabled()

    @pytest.mark.parametrize("locale", available_locales())
    def test_a_check_that_failed_whole_says_why_in_words(
            self, panel_of: Callable[[_Ltspice], object], locale: str,
            monkeypatch: pytest.MonkeyPatch) -> None:
        told: List[str] = []
        monkeypatch.setattr(QMessageBox, "critical", staticmethod(
            lambda _parent, _title, text: told.append(text)))
        with locale_override(locale):
            panel_of(_Ltspice({"verify_run0": _timed_out}))
            assert told == [t("report.Verify_failed", error=_why_timed_out())]
        assert "timed out" not in told[0]


    def test_another_can_be_started_after_one_that_failed(
            self, panel_of: Callable[[_Ltspice], object], monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *_told: None))
        panel = panel_of(_Ltspice({"verify_run0": _timed_out}))
        assert panel.verify_btn.isEnabled() and not panel.verify_cancel_btn.isEnabled()


class TestTheWindowIsClosedOverACheck:

    def test_the_check_ends_with_it_and_after_the_voltages(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch,
            tmp_path: Path) -> None:
        """LTspice went on by itself, every processor busy, and the thread
        that waited for it took the process down when it was freed."""
        runs, ended = threading.Event(), []

        def until_it_is_told_to_stop(
                _cir: Path, *, exe: str, stop: Callable[[], bool]) -> None:
            runs.set()
            while not stop():
                time.sleep(0.005)
            ended.append("the check")
            raise ltspice_verify._Cancelled()

        monkeypatch.setattr(ltspice_verify, "_run_ltspice_batch", until_it_is_told_to_stop)
        monkeypatch.setattr(window, "_emergency_zero_outputs",
                            lambda **_how: ended.append("the voltages"))
        _press_the_button_over_a_stage(window, monkeypatch, tmp_path)
        worker = window.amplifier.verifier.worker
        assert runs.wait(10.0)
        window.close()
        assert ended == ["the voltages", "the check"]
        assert worker.isFinished() and window.amplifier.verifier.worker is None


@pytest.mark.parametrize("cut", ["No. Variables: 3\n", "No. Points: 4\n", "Binary:\n"])
def test_a_waveform_cut_short_is_no_error_of_the_program(cut: str, tmp_path: Path) -> None:
    """LTspice ended while it wrote: the callers take a ``ValueError`` for "no
    waveform", and the figures of the run stand without it."""
    whole = _raw({name: np.arange(4.0) for name in ("time", "V(out)", "Ix(x1:A)")})
    path = tmp_path / "one.raw"
    path.write_bytes(whole)
    assert parse_raw(str(path))["n_points"] == 4
    part = cut.encode("utf-16-le")
    assert whole.count(part) == 1
    path.write_bytes(whole.replace(part, b""))
    with pytest.raises(ValueError, match=cut.split(":")[0]):
        parse_raw(str(path))
