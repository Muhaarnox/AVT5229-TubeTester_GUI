"""Drive the application against the simulated instrument and look at it.

A suite of pins says the parts behave; this says the application runs. It
opens a real main window, connects it to the simulated port, scans in each
of the three sweep modes through the application's own worker, walks every
plot tab and writes a picture of each one — so the plots can be looked at
rather than only counted.

    py tools/sim_gui_check.py                     # offscreen, writes images
    py tools/sim_gui_check.py --show              # a window on the screen
    py tools/sim_gui_check.py --out tmp/shots     # somewhere else

Images land in ``tmp/sim_gui`` by default, which is generated output and
may be deleted at any time.

The simulated clock is used for the instrument *and* for the application's
own waits, so a run with real settle times takes seconds. ``--real-time``
turns that off, for watching it happen at the speed a bench would.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE

# ── module local constants ──

# A grid small enough to run in a moment and wide enough to look like a
# family of curves rather than three dots.
UA_FROM, UA_TO, UA_STEP = 50.0, 250.0, 25.0
UG1_FROM, UG1_TO, UG1_STEP = -12.0, -2.0, 2.0
UG2_FROM, UG2_TO, UG2_STEP = 200.0, 250.0, 50.0
TRIODE_UG1_FROM, TRIODE_UG1_TO, TRIODE_UG1_STEP = -8.0, -1.0, 1.0

PENTODE = "EL84"
TRIODE = "6N6P"

# How long to let the application work before giving up on a step, in real
# seconds. Generous: a slow machine must not be called a failure.
STEP_TIMEOUT_S = 180.0
PUMP_INTERVAL_S = 0.01

DEFAULT_OUT = ROOT / "tmp" / "sim_gui"

# Where a headless Qt can find fonts to paint with.
SYSTEM_FONT_DIRS = (
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
    Path("/usr/share/fonts"),
    Path("/System/Library/Fonts"),
)

# Output stage put under the working line after the scans. A triode of
# this class on a few kilohms from a moderate supply: the operating
# point lands inside the measured family instead of past its edge.
# Heater to fall back on when the catalogue entry carries none:
# the indirectly heated receiving tubes in it share these.
FALLBACK_UH_V = 6.3
FALLBACK_IH_A = 0.76
# How much of a dialog text goes into the report line.
DIALOG_TEXT_CHARS = 90
# Let a debounced redraw come round before photographing it.
SETTLE_TICK_S = 1.0

# Milliwatts per watt: the catalogue gives current in mA.
MW_PER_W = 1000.0
# How much of the tube's dissipation rating the planned Health point is
# allowed to use. The catalogue point of an output pentode IS the
# rating, so running there meets the protection instead of measuring.
HEALTH_PLAN_PA_FRACTION = 0.7
# How many filled cells of the result row go into the report line.
HEALTH_ROW_CELLS = 8
# How long to wait for another subsystem to let go of the
# instrument before calling it stuck.
HW_RELEASE_TIMEOUT_S = 60.0
# Where the measurements this run produces are kept, under --out.
DATA_SUBDIR = "data"

WL_UB_V = 200.0
WL_RA_K = 5.0
WL_BIAS_V = -6.0


def install_dialog_answers(check) -> None:
    """Answer the application's dialogs instead of waiting for a human.

    A modal box in a headless run blocks for ever, so every one is
    answered the way a user would — and recorded, because a dialog nobody
    expected is a finding, not a formality.
    """
    from PySide6.QtWidgets import QMessageBox

    def answer(kind, default):
        def handler(_parent, title, text, *args, **kwargs):
            check.note(f"dialog [{kind}] {title}: "
                       f"{text.splitlines()[0][:DIALOG_TEXT_CHARS]}")
            return default
        return handler

    QMessageBox.question = staticmethod(
        answer("question", QMessageBox.StandardButton.Yes))
    QMessageBox.warning = staticmethod(
        answer("warning", QMessageBox.StandardButton.Ok))
    QMessageBox.information = staticmethod(
        answer("information", QMessageBox.StandardButton.Ok))
    QMessageBox.critical = staticmethod(
        answer("critical", QMessageBox.StandardButton.Ok))

    # A box BUILT and then exec()'d — the static helpers above never see
    # it, and a modal exec() in a headless run waits for a hand that is
    # not there. ``QMessageBox`` inherits ``exec`` from ``QDialog``, so
    # one patch covers both: a message box is answered and noted, and
    # any other modal is rejected and reported as a failure, because a
    # dialog the run did not expect means the run did not go as planned.
    from PySide6.QtWidgets import QDialog

    def exec_patch(self) -> int:
        if isinstance(self, QMessageBox):
            first_line = (self.text() or "").splitlines()
            check.note(f"dialog [box] {self.windowTitle()}: "
                       f"{(first_line[0] if first_line else '')[:DIALOG_TEXT_CHARS]}")
            button = self.defaultButton()
            if button is None:
                return int(QMessageBox.StandardButton.Ok)
            button.click()              # (the box is asked which was pressed)
            return self.result()
        check.fail(f"unexpected modal dialog: {type(self).__name__} "
                   f"{self.windowTitle()!r}")
        return int(QDialog.DialogCode.Rejected)

    QDialog.exec = exec_patch
    QDialog.exec_ = exec_patch


def _pump(app, done, timeout_s: float = STEP_TIMEOUT_S) -> bool:
    """Run the event loop until *done()* or the timeout. Wall time, always.

    The deadline deliberately uses ``perf_counter``: the simulated timebase
    replaces ``monotonic``, and a deadline measured on a clock the code
    under test advances would never expire.
    """
    started = time.perf_counter()
    while not done():
        app.processEvents()
        if time.perf_counter() - started > timeout_s:
            return False
        time.sleep(PUMP_INTERVAL_S)
    app.processEvents()
    return True


class Check:
    """One run of the application against the simulated instrument."""

    def __init__(self, out_dir: Path, *, show: bool, real_time: bool) -> None:
        self.out_dir = out_dir
        self.show = show
        self.real_time = real_time
        self.notes: List[str] = []
        self.images: List[Path] = []
        self.failures: List[str] = []

    # ── reporting ────────────────────────────────────────────────────────

    def note(self, text: str) -> None:
        self.notes.append(text)
        print(f"  {text}", flush=True)

    def fail(self, text: str) -> None:
        self.failures.append(text)
        print(f"  FAILED: {text}", flush=True)

    # ── steps ────────────────────────────────────────────────────────────

    def shoot(self, widget, name: str) -> None:
        """Write a picture of one plot widget."""
        from app.export_manager import render_plot_pixmap

        pixmap = render_plot_pixmap(widget)
        if pixmap is None or pixmap.isNull():
            self.fail(f"{name}: nothing rendered")
            return
        path = self.out_dir / f"{name}.png"
        if not pixmap.save(str(path)):
            self.fail(f"{name}: could not be written to {path}")
            return
        self.images.append(path)
        self.note(f"{name}: {pixmap.width()}x{pixmap.height()} -> {path.name}")

    def scan(self, window, app, *, tube_type: str, mode: str) -> List[Dict]:
        """One scan through the application's own worker, as a user starts it."""
        session = _session()
        session.insert(tube_type, "L1")

        index = window.lamp_combo.findText(tube_type)
        if index < 0:
            self.fail(f"{tube_type} is not in the lamp list")
            return []
        window.lamp_combo.setCurrentIndex(index)

        window.ua_start.setValue(UA_FROM)
        window.ua_stop.setValue(UA_TO)
        window.ua_step.setValue(UA_STEP)
        if mode == TOPOLOGY_TRIODE:
            window.ug1_start.setValue(TRIODE_UG1_FROM)
            window.ug1_stop.setValue(TRIODE_UG1_TO)
            window.ug1_step.setValue(TRIODE_UG1_STEP)
        else:
            window.ug1_start.setValue(UG1_FROM)
            window.ug1_stop.setValue(UG1_TO)
            window.ug1_step.setValue(UG1_STEP)
        if mode == TOPOLOGY_PENTODE:
            window.ug2_sweep_radio.setChecked(True)
            window.ug2_start.setValue(UG2_FROM)
            window.ug2_stop.setValue(UG2_TO)
            window.ug2_step.setValue(UG2_STEP)
        elif mode == "track":
            window.ug2_track_radio.setChecked(True)

        # The heater is on: a scan of a cold tube measures nothing, and the
        # application rightly asks before running one.
        window.preheat_enabled.setChecked(True)
        if window.uh_input.value() <= 0.0:
            window.uh_input.setValue(FALLBACK_UH_V)
        window.srk_measure_separately.setChecked(False)
        window._run_scan()
        if not window.scan_in_progress:
            self.fail(f"{mode}: the scan never started")
            return []
        if not _pump(app, lambda: not window.scan_in_progress):
            self.fail(f"{mode}: the scan did not finish in time")
            return []

        points = [p for p in window.plot_mgr.points
                  if p.get("series_id", 0) == 0]
        if not points:
            self.fail(f"{mode}: the scan produced no points")
            return []
        # Curves are counted the way the mode groups them: with the screen
        # tracking the anode, Ug2 is unique per point and grouping by it
        # would report one curve per point whatever the plot does.
        if mode == TOPOLOGY_PENTODE:
            keys = {(round(p["ug1"], 1), round(p.get("ug2", 0.0)))
                    for p in points}
        else:
            keys = {round(p["ug1"], 1) for p in points}
        self.note(f"{mode}: {len(points)} points in {len(keys)} curves, "
                  f"Ia {min(p['ia'] for p in points):.2f}"
                  f"-{max(p['ia'] for p in points):.2f} mA")
        return points

    def plot_tabs(self, window, app, prefix: str) -> None:
        """Walk every plot tab and photograph what it shows."""
        tabs = window.plot_tabs
        for index in range(tabs.count()):
            tabs.setCurrentIndex(index)
            app.processEvents()
            title = tabs.tabText(index) or f"tab{index}"
            widget = tabs.widget(index)
            plot = _first_plot_widget(widget)
            if plot is None:
                self.note(f"{title}: no plot of its own, skipped")
                continue
            # ASCII only: a tab titled "Gm/Rp/mu" with the Greek letter
            # would put it straight into the file name.
            safe = "".join(c if c.isascii() and c.isalnum() else "_"
                           for c in title).strip("_")
            self.shoot(plot, f"{prefix}_{safe.lower()}")

    def working_line(self, window, app, prefix: str) -> None:
        """Put the working line over the measured family and photograph it."""
        panel = getattr(window, "amp_control_panel", None)
        if panel is None:
            self.fail("the window has no amplifier panel any more")
            return
        panel.ub_spin.setValue(WL_UB_V)
        panel.ra_spin.setValue(WL_RA_K)
        panel.ug1_spin.setValue(WL_BIAS_V)
        window.load_line_cb.setChecked(True)
        app.processEvents()
        # The layer recomputes on a debounce, so let the timer come round.
        _pump(app, lambda: False, timeout_s=SETTLE_TICK_S)

        controller = getattr(window, "working_line", None)
        if controller is None:
            self.fail("the working-line layer is gone")
            return
        xs = controller._line_item.getData()[0]
        if xs is None or len(xs) < 2:
            self.fail(f"{prefix}: no working line was drawn")
        else:
            q_xs = controller._q_item.getData()[0]
            isect_xs = controller._isect_item.getData()[0]
            self.note(f"{prefix}: working line {len(xs)} vertices, "
                      f"{0 if q_xs is None else len(q_xs)} operating point, "
                      f"{0 if isect_xs is None else len(isect_xs)} crossings")
        self.shoot(window.plot, f"{prefix}_2d_working_line")

    def optimizer(self, window, app) -> None:
        """Run the optimizer and photograph its Pareto front."""
        panel = getattr(window, "amp_control_panel", None)
        if panel is None or not hasattr(panel, "optimizer"):
            self.fail("the optimizer controls are gone")
            return
        if not window.amp_engine.has_data:
            self.fail("the analysis engine was given no data")
            return
        # The optimizer section is collapsed until the user opens it, and
        # a collapsed group disables its children. Clicking a disabled
        # button emits nothing at all, so without this the step would
        # report an empty plot and say nothing about the reason.
        panel.optimizer.setChecked(True)
        app.processEvents()
        if not panel.optimizer.opt_run_btn.isEnabled():
            self.fail("the optimizer Run button stays disabled when the "
                      "section is open")
            return
        panel.optimizer.opt_run_btn.click()
        app.processEvents()
        if not _pump(app, lambda: window.amplifier.optimizer.worker is None):
            self.fail("the optimizer did not finish in time")
            return
        tab = window.amplifier_tab
        series = [item for item in tab.pareto_plot.listDataItems()
                  if item.getData()[0] is not None]
        if not series:
            self.fail("the Pareto plot came out empty")
        else:
            drawn = sum(len(item.getData()[0]) for item in series)
            self.note(f"optimizer: {len(series)} series, {drawn} points "
                      f"on the Pareto plot")
        tab.show_pareto()
        app.processEvents()
        self.shoot(tab.pareto_plot, "amp_pareto")

    def compare(self, window, app, runs: Dict[str, List[Dict]]) -> None:
        """Put the measured runs side by side and match them."""
        tab = getattr(window, "compare_tab", None)
        if tab is None:
            self.fail("the window has no Compare tab any more")
            return
        saved = tab.table.rowCount()            # (the scans are there already, read from their files)
        for index, (mode, points) in enumerate(sorted(runs.items())):
            tab.add_entry({
                "lamp_type": PENTODE if mode != TOPOLOGY_TRIODE else TRIODE,
                "lamp_id": f"{mode}_tube",
                "name": f"run_{mode}",
                "timestamp": f"2026-11-16T10:{index:02d}:00",
                "points": points,
                "data": {"topology": TOPOLOGY_TRIODE if mode == TOPOLOGY_TRIODE
                         else TOPOLOGY_PENTODE},
            })
        app.processEvents()
        if tab.table.rowCount() != saved + len(runs):
            self.fail(f"compare: {tab.table.rowCount()} rows "
                      f"for {len(runs)} runs beside {saved} saved")
            return

        from PySide6.QtCore import Qt

        for row in range(tab.table.rowCount()):
            item = tab.table.item(row, 0)
            if item is not None:
                item.setCheckState(Qt.CheckState.Checked)
        tab._draw()
        app.processEvents()
        drawn = [item for item in tab.curves.plot.listDataItems()
                 if item.getData()[0] is not None
                 and len(item.getData()[0]) > 1]
        self.note(f"compare: {tab.table.rowCount()} runs, "
                  f"{len(drawn)} curves drawn")
        if not drawn:
            self.fail("compare: nothing was drawn")
        self.shoot(tab.curves.plot, "compare_overlay")

    def report_pdf(self, window, points: List[Dict]) -> None:
        """Write the scan report and read its text back out of the file."""
        from PySide6.QtPdf import QPdfDocument

        from app.report import generate_pdf_report

        path = self.out_dir / "scan_report.pdf"
        meta = window.records.scan or {}
        try:
            generate_pdf_report(
                str(path),
                tube_type=meta.get("tube_type") or window.lamp_combo.currentText(),
                lamp_id=meta.get("lamp_id", "L1"),
                points=points,
                scan_meta=meta or None,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            self.fail(f"report: {exc}")
            return
        if not path.exists() or not path.read_bytes().startswith(b"%PDF"):
            self.fail("report: the file is not a PDF")
            return
        doc = QPdfDocument()
        if doc.load(str(path)) != QPdfDocument.Error.None_:
            self.fail("report: the PDF will not open")
            return
        text = "\n".join(doc.getAllText(page).text()
                         for page in range(doc.pageCount()))
        if not text.strip():
            self.fail("report: the PDF carries no text")
            return
        self.note(f"report: {doc.pageCount()} page(s), "
                  f"{len(text)} characters of text -> {path.name}")

    def _plan_health(self, tab, tube_type: str) -> bool:
        """Put a workable operating point in the plan, from the catalogue.

        The catalogue point of an output pentode is its MAXIMUM rating --
        EL84 sits at twelve watts there -- so running the test at it
        trips the dissipation protection on the way in. That is correct
        behaviour and a useless scenario, so the anode voltage is backed
        off until the planned point is a fraction of the rating: a
        test stops short of protection rather than
        discovering it.
        """
        from lm19.config import find_lamp

        # The tab reads its OWN tube selector; the one on the Measure
        # screen is a different control and setting it changes nothing
        # here.
        index = tab.tube_combo.findText(tube_type)
        if index < 0:
            self.fail(f"{tube_type} is not in the Health tube list")
            return False
        tab.tube_combo.setCurrentIndex(index)
        tab.plan.reset_btn.click()          # fill the plan from the lamp

        lamp = find_lamp(tab.ctx.get_lamps() or [], tube_type)
        if lamp is None:
            self.fail(f"no catalogue entry for {tube_type}")
            return False
        if lamp.ia > 0 and lamp.pa_max > 0:
            budget_v = (HEALTH_PLAN_PA_FRACTION * lamp.pa_max
                        * MW_PER_W / lamp.ia)
            tab.plan.ua_target.setValue(min(lamp.ua, budget_v))
        planned_w = (tab.plan.ua_target.value() * lamp.ia) / MW_PER_W
        self.note(f"health: plan Ua={tab.plan.ua_target.value():.0f} V "
                  f"Ug1={tab.plan.ug1_target.value():.2f} V "
                  f"Ug2={tab.plan.ug2_target.value():.0f} V "
                  f"-> about {planned_w:.1f} W of {lamp.pa_max:.1f} W")
        return True

    def health(self, window, app) -> None:
        """A Health test through the application's own tab and worker."""
        tab = getattr(window, "health_tab", None)
        if tab is None:
            self.note("no Health tab on this window, skipped")
            return
        session = _session()
        session.insert(PENTODE, "L1")
        # State of the link before the test: a Health run refuses to start
        # without one, and a connection lost during the scans would show
        # up here as a refusal with no explanation.
        client = getattr(window.conn_mgr, "client", None)
        self.note(f"health: connected={window.conn_mgr.is_connected} "
                  f"port_open={bool(client and client.is_open())} "
                  f"lamp_id={window.lamp_id_edit.text()!r}")
        # The scan before this one hands the instrument to its reset
        # worker, and the ownership arbiter refuses a Health start while
        # anyone else is driving. A user would simply press the button a
        # moment later; so does this.
        if not _pump(app, lambda: window._hw_busy_reason("") is None,
                     timeout_s=HW_RELEASE_TIMEOUT_S):
            self.fail("health: the instrument was never released by "
                      f"{window._hw_busy_reason('')}")
            return
        if not self._plan_health(tab, PENTODE):
            return

        # The heater is NOT commanded here on purpose: the tab brings a
        # cold tube up itself, and that preheat now waits on the same
        # simulated clock as everything else, so the whole path -- ramp,
        # warm-up, test -- is what the run exercises.
        button = getattr(tab.run, "quick_btn", None)
        if button is None:
            self.fail("the Health tab has no quick-test button any more")
            return
        before = tab.table.rowCount()
        button.click()
        app.processEvents()
        if not _pump(app, lambda: (not getattr(tab.run, "goes_on", False)
                                   and not getattr(
                                       tab.run, "waits_for_its_preheat",
                                       False))):
            self.fail("health: the test did not finish in time")
            return

        rows = tab.table.rowCount()
        if rows <= before:
            self.fail("health: the test left no measurement behind")
            return
        self.note(f"health: finished, history holds {rows} rows")
        self._report_health_row(tab, rows - 1)

    def _report_health_row(self, tab, row: int) -> None:
        """Say what the measurement actually found."""
        cells = []
        for column in range(tab.table.columnCount()):
            item = tab.table.item(row, column)
            if item is None or not item.text().strip():
                continue
            header = tab.table.horizontalHeaderItem(column)
            label = header.text() if header is not None else str(column)
            cells.append(f"{label}={item.text()}")
            if len(cells) >= HEALTH_ROW_CELLS:
                break
        self.note("health: " + ", ".join(cells))


def _session():
    from lm19.simulator.session import session

    return session


def _first_plot_widget(widget):
    """The first pyqtgraph plot inside a tab, if it has one."""
    import pyqtgraph as pg

    if isinstance(widget, pg.PlotWidget):
        return widget
    found = widget.findChildren(pg.PlotWidget)
    return found[0] if found else None


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="where the pictures go")
    parser.add_argument("--show", action="store_true",
                        help="put the window on the screen")
    parser.add_argument("--real-time", action="store_true",
                        help="let the application wait real seconds")
    parser.add_argument("--skip-health", action="store_true")
    args = parser.parse_args(argv)

    if not args.show:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        # Without a font directory the offscreen platform finds no fonts
        # at all and paints every string as an empty box: the pictures
        # would come out with no labels, axes or legends on them.
        if not os.environ.get("QT_QPA_FONTDIR"):
            for font_dir in SYSTEM_FONT_DIRS:
                if font_dir.is_dir():
                    os.environ["QT_QPA_FONTDIR"] = str(font_dir)
                    break

    from PySide6.QtWidgets import QApplication

    import i18n_setup
    from lm19.constants import SIMULATED_PORT
    from lm19.simulator.session import session
    from lm19.simulator.timebase import virtual_timebase

    i18n_setup.setup("en")
    app = QApplication.instance() or QApplication([])

    args.out.mkdir(parents=True, exist_ok=True)

    # A run against the simulated instrument must not land in the
    # operator's measurement store: the application saves every scan and
    # every Health result, and those are simulated tubes. The stores are
    # pointed at a folder of this run instead -- the same hook the test
    # suite uses, and the only one: the directories are resolved from it.
    store = args.out / DATA_SUBDIR
    store.mkdir(parents=True, exist_ok=True)
    from lm19 import health_measurements, health_refs, measurements

    measurements._root = lambda: store
    health_measurements._root = lambda: store
    health_refs._root = lambda: store       # a first test saves a baseline

    check = Check(args.out, show=args.show, real_time=args.real_time)
    check.note(f"measurements of this run go to {store}")
    install_dialog_answers(check)

    from app.main_window import MainWindow

    window = MainWindow()
    if args.show:
        window.show()
    app.processEvents()

    def run_everything():
        port_index = window.port_combo.findText(SIMULATED_PORT)
        if port_index < 0:
            check.fail(f"the {SIMULATED_PORT} port is not offered")
            return
        window.port_combo.setCurrentIndex(port_index)
        window.connect_btn.click()
        app.processEvents()
        if not window.conn_mgr.is_connected:
            check.fail("the application did not connect to the simulator")
            return
        check.note(f"connected to {SIMULATED_PORT}")

        runs: Dict[str, List[Dict]] = {}
        for tube_type, mode in ((PENTODE, TOPOLOGY_PENTODE), (PENTODE, "track"),
                                (TRIODE, TOPOLOGY_TRIODE)):
            print(f"[scan] {tube_type} / {mode}", flush=True)
            points = check.scan(window, app, tube_type=tube_type, mode=mode)
            if points:
                runs[mode] = points
                check.plot_tabs(window, app, mode)

        if runs:
            last = runs[sorted(runs)[-1]]
            print("[working line]", flush=True)
            check.working_line(window, app, TOPOLOGY_TRIODE if TOPOLOGY_TRIODE in runs
                               else sorted(runs)[-1])
            # Again with the layer on: the operating point and the swing
            # markers are fed to the maps and the transfer plot too, and
            # the first pass photographed them before it existed.
            check.plot_tabs(window, app, "wl")
            print("[optimizer]", flush=True)
            check.optimizer(window, app)
            print("[compare]", flush=True)
            check.compare(window, app, runs)
            print("[report]", flush=True)
            check.report_pdf(window, last)

        if not args.skip_health:
            print("[health]", flush=True)
            check.health(window, app)

    try:
        if args.real_time:
            session.configure(virtual_clock=False)
            run_everything()
        else:
            with virtual_timebase(session) as clock:
                run_everything()
                check.note(f"{clock.now:.0f} s of simulated time")
    finally:
        window.close()
        app.processEvents()

    print(f"\n{len(check.images)} images in {args.out}")
    if check.failures:
        print(f"{len(check.failures)} failures:")
        for text in check.failures:
            print(f"  {text}")
        return 1
    print("no failures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
