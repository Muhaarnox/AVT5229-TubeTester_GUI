"""Fresh-scan UI check: scan on SIM in three tube modes, then look at every
display mode, fit the three models through the dialog and run the amplifier
matrix on the fresh data.

    py tools/low_priority.py py -X utf8 tools/ui_check/scan_check.py
    ... --modes triode,pentode,track   --parts scan,display,fit,amp,extra,leak
    ... --platform offscreen

Everything lands in tmp/ui_check/scan/out (pictures, json, texts);
both measurement stores are redirected to tmp/ui_check/scan/store
BEFORE the window exists.
"""
from __future__ import annotations

import argparse
import html as html_mod
import json
import logging
import os
import re
import sys
import time
import traceback
from pathlib import Path

APP = Path(__file__).resolve().parents[2]
# pictures, dumps and the redirected stores: generated output
HERE = APP / "tmp" / "ui_check" / "scan"
HERE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP / "tools"))
from app.match_panel import MATCH_SOURCE_VISIBLE
from app.plot_manager import TRANSFER_VIEW_DATASHEET
from lm19.amp_engine import WARN_MODEL_FALLBACK
from lm19.constants import (
    MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_KOREN,
    MODEL_TYPE_REEFMAN,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
)

WINDOW_W, WINDOW_H = 1536, 793
FONT_DIR = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"


def dump_json(path: Path, data: object) -> None:
    """Write a record of a run. It may hold numpy numbers and paths: it
    is made plain first, then written by the project's one JSON writer."""
    write_json(path, json.loads(json.dumps(data, default=str)))


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="native", choices=["native", "offscreen"])
    ap.add_argument("--modes", default="triode,pentode,track")
    ap.add_argument("--parts", default="scan,display,fit,amp,extra,leak")
    ap.add_argument("--out", default="out")
    return ap.parse_args()


ARGS = parse_args()
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")
if ARGS.platform == "offscreen":
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ.setdefault("QT_QPA_FONTDIR", str(FONT_DIR))

OUT = HERE / ARGS.out
OUT.mkdir(parents=True, exist_ok=True)
STORE = HERE / f"store_{ARGS.out}"
STORE.mkdir(parents=True, exist_ok=True)
PARTS = set(ARGS.parts.split(","))

import i18n_setup  # noqa: E402
from lm19.io_utils import append_json_line, write_json  # noqa: E402

i18n_setup.setup("en")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from app.ui_theme import app_font  # noqa: E402

app.setFont(app_font())
app.styleHints().setColorScheme(Qt.ColorScheme.Light)

# ── storage redirect: BEFORE any window exists ──
from lm19 import health_measurements, measurements  # noqa: E402

measurements._root = lambda: STORE
health_measurements._root = lambda: STORE

import numpy as np  # noqa: E402
import pyqtgraph as pg  # noqa: E402

from i18n_setup import t  # noqa: E402

# ── reporting ──
LOG = []
CASE = {"tag": "startup"}
WARN_RECORDS = []          # (case, logger, level, message)
DIALOGS = []               # (case, kind, title, full text)


def note(text: str) -> None:
    LOG.append(text)
    print("  " + text, flush=True)


class _CaseHandler(logging.Handler):
    def emit(self, record):
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001
            msg = str(record.msg)
        WARN_RECORDS.append((CASE["tag"], record.name, record.levelname, msg))


root_log = logging.getLogger()
root_log.setLevel(logging.INFO)
_fh = logging.FileHandler(OUT / "run.log", mode="w", encoding="utf-8")
_fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
root_log.addHandler(_fh)
_ch = _CaseHandler(level=logging.WARNING)
root_log.addHandler(_ch)


def _record_dialog(kind, title, text):
    DIALOGS.append((CASE["tag"], kind, title, text))
    first = (text or "").replace("\n", " | ")
    note(f"DIALOG[{kind}] {title}: {first[:400]}")


DIALOG_ANSWER = {"warning": QMessageBox.StandardButton.Ok}


def _install_dialogs(window_getter):
    def answer(kind, default):
        def handler(_parent, title, text, *args, **kwargs):
            _record_dialog(kind, title, text)
            # A question with a Yes/No pair: answer Yes unless told otherwise
            buttons = args[0] if args else kwargs.get("buttons")
            if kind == "warning" and buttons is not None:
                try:
                    if int(buttons) & int(QMessageBox.StandardButton.Yes):
                        return DIALOG_ANSWER.get("warning_yesno", QMessageBox.StandardButton.Yes)
                except TypeError:
                    pass
            return default
        return handler

    QMessageBox.question = staticmethod(answer("question", QMessageBox.StandardButton.Yes))
    QMessageBox.warning = staticmethod(answer("warning", QMessageBox.StandardButton.Ok))
    QMessageBox.information = staticmethod(answer("information", QMessageBox.StandardButton.Ok))
    QMessageBox.critical = staticmethod(answer("critical", QMessageBox.StandardButton.Ok))

    from PySide6.QtWidgets import QFileDialog, QInputDialog

    def get_double(_parent, title, label, value=0.0, *a, **k):
        _record_dialog("inputdouble", title, f"{label} [value {value}]")
        return float(value), True
    QInputDialog.getDouble = staticmethod(get_double)

    def get_save(*a, **k):
        _record_dialog("filedialog", "save", str(a[1:3]))
        return "", ""
    QFileDialog.getSaveFileName = staticmethod(get_save)
    QFileDialog.getOpenFileName = staticmethod(get_save)

    def exec_patch(self) -> int:
        if isinstance(self, QMessageBox):
            _record_dialog("box", self.windowTitle(), self.text() or "")
            return int(QMessageBox.StandardButton.Ok)
        handler = EXEC_HANDLERS.get(type(self).__name__)
        if handler is not None:
            return handler(self)
        # snapshot any other modal and reject it
        name = f"dialog_{CASE['tag'].replace('/', '_')}_{type(self).__name__}"
        try:
            if ARGS.platform == "native":
                self.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
            self.adjustSize()
            self.show()
            pump(0.4)
            self.grab().save(str(OUT / f"{name}.png"))
            texts = [w.text() for w in self.findChildren(__import__(
                "PySide6.QtWidgets", fromlist=["QLabel"]).QLabel) if w.text()]
            (OUT / f"{name}.txt").write_text("\n".join(texts), encoding="utf-8")
        except Exception:  # noqa: BLE001
            note(f"snapshot of {type(self).__name__} failed: {traceback.format_exc()}")
        _record_dialog("modal", type(self).__name__, self.windowTitle())
        self.close()
        return int(QDialog.DialogCode.Rejected)

    QDialog.exec = exec_patch
    QDialog.exec_ = exec_patch


EXEC_HANDLERS = {}


REAL_SLEEP = time.sleep


def pump(seconds: float) -> None:
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        app.processEvents()
        REAL_SLEEP(0.01)
    app.processEvents()


def pump_until(done, timeout: float) -> bool:
    start = time.perf_counter()
    while not done():
        app.processEvents()
        if time.perf_counter() - start > timeout:
            return False
        REAL_SLEEP(0.005)
    app.processEvents()
    return True


def html_to_text(h: str) -> str:
    h = re.sub(r"<br\s*/?>", "\n", h)
    h = re.sub(r"</(p|div|tr|h\d|li)>", "\n", h)
    h = re.sub(r"</td>", " | ", h)
    h = re.sub(r"<[^>]+>", "", h)
    return html_mod.unescape(h)


def shot(widget, name: str) -> Path:
    path = OUT / f"{name}.png"
    pix = widget.grab()
    pix.save(str(path))
    return path


def safe(text: str) -> str:
    return "".join(c if c.isascii() and c.isalnum() else "_" for c in text).strip("_")


# ── plot facts ──

def plot_facts(pw) -> dict:
    pi = pw.getPlotItem()
    facts = {"title": getattr(pi.titleLabel, "text", ""),
             "bottom": pi.getAxis("bottom").labelText,
             "bottom_units": pi.getAxis("bottom").labelUnits,
             "left": pi.getAxis("left").labelText,
             "left_units": pi.getAxis("left").labelUnits,
             "view": [list(map(float, r)) for r in pi.viewRange()],
             "items": [], "images": [], "legend": []}
    if pi.legend is not None:
        for _s, label in pi.legend.items:
            facts["legend"].append(label.text)
    for it in pi.items:
        if isinstance(it, pg.PlotDataItem):
            x, y = it.getData()
            if x is None or len(x) == 0:
                continue
            x = np.asarray(x, dtype=float)
            y = np.asarray(y, dtype=float)
            ok = np.isfinite(x) & np.isfinite(y)
            if not ok.any():
                continue
            pen = it.opts.get("pen")
            try:
                style = int(pg.mkPen(pen).style().value)
            except Exception:  # noqa: BLE001
                style = None
            facts["items"].append({
                "name": it.name(), "n": int(len(x)), MATCH_SOURCE_VISIBLE: it.isVisible(),
                "x": [round(float(x[ok].min()), 2), round(float(x[ok].max()), 2)],
                "y": [round(float(y[ok].min()), 3), round(float(y[ok].max()), 3)],
                "symbol": it.opts.get("symbol"), "pen_style": style,
            })
        elif isinstance(it, pg.ImageItem) and it.image is not None:
            br = it.mapRectToParent(it.boundingRect())
            lv = it.getLevels()
            facts["images"].append({
                "shape": list(it.image.shape), MATCH_SOURCE_VISIBLE: it.isVisible(),
                "x": [round(br.left(), 2), round(br.right(), 2)],
                "y": [round(br.top(), 3), round(br.bottom(), 3)],
                "levels": None if lv is None else [round(float(v), 4) for v in np.ravel(lv)[:2]],
                "finite_range": [round(float(np.nanmin(it.image)), 4),
                                 round(float(np.nanmax(it.image)), 4)]
                if np.isfinite(it.image).any() else None,
            })
    return facts


def drawn_points(pw, visible_only=True):
    pts = []
    for it in pw.getPlotItem().items:
        if isinstance(it, pg.PlotDataItem):
            if visible_only and not it.isVisible():
                continue
            x, y = it.getData()
            if x is None:
                continue
            pts.extend(zip(np.asarray(x, float), np.asarray(y, float)))
    return np.array(pts) if pts else np.zeros((0, 2))


def coverage(measured, drawn, tol_x=0.05, tol_y=0.005):
    if len(drawn) == 0:
        return 0.0, len(measured)
    missing = 0
    for p in measured:
        d = np.abs(drawn[:, 0] - p["ua"]) <= tol_x
        d &= np.abs(drawn[:, 1] - p["ia"]) <= max(tol_y, 1e-3 * abs(p["ia"]))
        if not d.any():
            missing += 1
    return 1.0 - missing / max(1, len(measured)), missing


def save_facts(name, facts):
    dump_json((OUT / f"{name}.json"), facts)


# ── application ──

_install_dialogs(lambda: None)

from app.main_window import MainWindow  # noqa: E402
from app.model_words import fitted_model_alert  # noqa: E402
from lm19.amplifier.constants import (  # noqa: E402
    CIRCUIT_CF, CIRCUIT_PP, CIRCUIT_SE, CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT, HD_METHOD_AUTO, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT,
)
from lm19.constants import SIMULATED_PORT  # noqa: E402
from lm19.simulator.session import session  # noqa: E402
from lm19.simulator.timebase import virtual_timebase  # noqa: E402
from lm19.protocol import LM19Serial  # noqa: E402

# Pace the instrument in REAL time (a few ms per snapshot): under the
# virtual clock the worker would otherwise deliver a whole scan before the
# GUI thread looks at it once, and there would be no "live" plot to see.
_orig_snapshot = LM19Serial.get_snapshot


def _paced_snapshot(self, *a, **k):
    REAL_SLEEP(0.004)
    return _orig_snapshot(self, *a, **k)


LM19Serial.get_snapshot = _paced_snapshot

MODES = {
    TOPOLOGY_TRIODE: dict(tube="6N6P", ua=(25.0, 250.0, 25.0), ug1=(-10.0, -1.0, 1.0),
                   ug2=None, track=False, srk_sep=True, name="chk_triode", lamp_id="T1"),
    TOPOLOGY_PENTODE: dict(tube="EL84", ua=(25.0, 300.0, 25.0), ug1=(-14.0, -2.0, 2.0),
                    ug2=(150.0, 250.0, 50.0), track=False, srk_sep=False,
                    name="chk_pentode", lamp_id="P1"),
    "track": dict(tube="EL84", ua=(25.0, 300.0, 25.0), ug1=(-16.0, -2.0, 2.0),
                  ug2=None, track=True, srk_sep=False, name="chk_track", lamp_id="C1"),
}

# operating points for the amplifier matrix (decided from the scanned data)
STAGES = {
    TOPOLOGY_TRIODE: {
        CIRCUIT_SE: dict(ub=250.0, ra=5.0, bias=-5.0, swing=2.0),
        CIRCUIT_SE_XFMR: dict(ub=150.0, ra=4.0, ra_dc=0.2, bias=-7.0, swing=2.0),
        CIRCUIT_CF: dict(ub=200.0, rk=3.0, rl=10.0, bias=-4.0, swing=4.0),
        CIRCUIT_PP: dict(ub=150.0, raa=8.0, pp_ra_dc=0.2, bias=-7.0, swing=6.0),
    },
    TOPOLOGY_PENTODE: {
        CIRCUIT_SE: dict(ub=300.0, ra=5.0, bias=-8.0, swing=3.0),
        CIRCUIT_SE_XFMR: dict(ub=250.0, ra=5.2, ra_dc=0.07, bias=-8.0, swing=4.0),
        CIRCUIT_CF: dict(ub=250.0, rk=1.0, rl=10.0, bias=-8.0, swing=4.0),
        CIRCUIT_PP: dict(ub=250.0, raa=8.0, pp_ra_dc=0.1, bias=-10.0, swing=4.0),
    },
    "track": {
        CIRCUIT_SE: dict(ub=300.0, ra=5.0, bias=-10.0, swing=3.0),
        CIRCUIT_SE_XFMR: dict(ub=250.0, ra=3.5, ra_dc=0.1, bias=-8.0, swing=4.0),
        CIRCUIT_CF: dict(ub=250.0, rk=1.0, rl=10.0, bias=-10.0, swing=4.0),
        CIRCUIT_PP: dict(ub=250.0, raa=5.0, pp_ra_dc=0.1, bias=-12.0, swing=6.0),
    },
}
UG2_CALC = {TOPOLOGY_PENTODE: 250.0}
HD_METHODS = [HD_METHOD_AUTO, HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT]
CIRCUITS = [CIRCUIT_SE, CIRCUIT_SE_XFMR, CIRCUIT_CF, CIRCUIT_PP]
BEST_MODEL = {TOPOLOGY_TRIODE: MODEL_TYPE_KOREN, TOPOLOGY_PENTODE: MODEL_TYPE_REEFMAN, "track": MODEL_TYPE_KOREN}

SUMMARY = {"scans": {}, "amp": [], "fits": {}, "checks": []}


def check(ok: bool, text: str) -> None:
    SUMMARY["checks"].append(("OK" if ok else "FAIL", CASE["tag"], text))
    note(("CHECK OK   " if ok else "CHECK FAIL ") + text)


def build_window():
    w = MainWindow()
    if ARGS.platform == "native":
        w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    w.resize(WINDOW_W, WINDOW_H)
    w.show()
    pump(0.5)
    note(f"window {w.width()}x{w.height()} style={app.style().name()} "
         f"platform={app.platformName()}")
    return w


def connect(w) -> bool:
    idx = w.port_combo.findText(SIMULATED_PORT)
    if idx < 0:
        note("SIM port not offered")
        return False
    w.port_combo.setCurrentIndex(idx)
    w.connect_btn.click()
    pump(0.3)
    note(f"connected={w.conn_mgr.is_connected}")
    return w.conn_mgr.is_connected


# ── scan ──

def store_files():
    return {p: p.stat().st_mtime for p in STORE.rglob("*.json")}


def run_scan(w, mode: str, *, during=None, clear_before=True):
    cfg = MODES[mode]
    CASE["tag"] = f"{mode}/scan"
    session.insert(cfg["tube"], cfg["lamp_id"])
    if clear_before:
        w.plot_mgr.clear_all()
    idx = w.lamp_combo.findText(cfg["tube"])
    w.lamp_combo.setCurrentIndex(idx)
    pump(0.1)
    w.lamp_id_edit.setText(cfg["lamp_id"])
    w.measurement_name_edit.setText(cfg["name"])
    w.ua_start.setValue(cfg["ua"][0])
    w.ua_stop.setValue(cfg["ua"][1])
    w.ua_step.setValue(cfg["ua"][2])
    w.ug1_start.setValue(cfg["ug1"][0])
    w.ug1_stop.setValue(cfg["ug1"][1])
    w.ug1_step.setValue(cfg["ug1"][2])
    if cfg["ug2"] is not None:
        w.ug2_sweep_radio.setChecked(True)
        w.ug2_start.setValue(cfg["ug2"][0])
        w.ug2_stop.setValue(cfg["ug2"][1])
        w.ug2_step.setValue(cfg["ug2"][2])
    elif cfg["track"]:
        w.ug2_track_radio.setChecked(True)
    w.preheat_enabled.setChecked(True)
    if w.uh_input.value() <= 0.0:
        w.uh_input.setValue(6.3)
    w.srk_measure_separately.setChecked(cfg["srk_sep"])
    w.left_tabs.setCurrentIndex(0)
    w.plot_tabs.setCurrentIndex(w.plot_tabs.indexOf(w.plot))
    before = store_files()
    n_dialogs = len(DIALOGS)
    w._run_scan()
    if not w.scan_in_progress:
        note(f"{mode}: scan did not start")
        return None
    total = max(1, w.scan_total_points)
    live_shots = {0.3: False, 0.6: False}
    during_done = False

    def done():
        nonlocal during_done
        n = len([p for p in w.plot_mgr.points if p.get("series_id", 0) == 0])
        frac = n / max(1, w.scan_total_points or total)
        for f in list(live_shots):
            if not live_shots[f] and frac >= f:
                live_shots[f] = True
                shot(w.plot, f"{mode}_live_{int(f*100)}pct_plot")
                shot(w, f"{mode}_live_{int(f*100)}pct_window")
                save_facts(f"{mode}_live_{int(f*100)}pct_plot", plot_facts(w.plot))
                note(f"{mode}: live shot at {n}/{w.scan_total_points} points")
        if during is not None and not during_done and frac >= 0.45:
            during_done = True
            during(w)
        return not w.scan_in_progress

    t0 = time.perf_counter()
    if not pump_until(done, 400):
        note(f"{mode}: scan timeout")
        return None
    note(f"{mode}: scan finished in {time.perf_counter() - t0:.1f} s real")
    # SRK after scan / save / summary dialog
    pump_until(lambda: any(d[2] == t("msg.Scan_summary_title") for d in DIALOGS[n_dialogs:]),
               120)
    pump_until(lambda: w._hw_busy_reason("") is None, 60)
    pump(0.5)
    after = store_files()
    new = [p for p in after if p not in before or after[p] != before.get(p)]
    points = [p for p in w.plot_mgr.points if p.get("series_id", 0) == 0]
    info = {"points_on_plot": len(points), "new_files": [str(p) for p in new],
            "srk_label": w.srk_label.text(), "quality_label": w.quality_label.text(),
            "dialogs": [d for d in DIALOGS[n_dialogs:]],
            "scan_total_points": w.scan_total_points,
            "progress_format": w.scan_progress_bar.format()}
    if new:
        data = json.loads(Path(new[-1]).read_text(encoding="utf-8"))
        info["file"] = {k: v for k, v in data.items() if k not in ("points", "srk_points")}
        info["file_points"] = len(data.get("points", []))
        info["file_srk_points"] = len(data.get("srk_points", []))
        fpts = data.get("points", [])
        if fpts:
            info["file_ug2_range"] = [min(p.get("ug2", 0) for p in fpts),
                                      max(p.get("ug2", 0) for p in fpts)]
            info["file_ua_range"] = [min(p["ua"] for p in fpts), max(p["ua"] for p in fpts)]
            info["file_ug1_levels"] = sorted({round(p["ug1"], 1) for p in fpts})
            info["file_keys"] = sorted({k for p in fpts for k in p})
    SUMMARY["scans"][mode] = info
    save_facts(f"{mode}_scan_info", info)
    shot(w, f"{mode}_after_scan_window")
    shot(w.plot, f"{mode}_after_scan_plot")
    save_facts(f"{mode}_after_scan_plot", plot_facts(w.plot))
    # Is every measured point on the 2D plot, and how many curves?
    cov, missing = coverage(points, drawn_points(w.plot))
    note(f"{mode}: 2D coverage {cov:.3f} (missing {missing}); srk={info['srk_label']!r}")
    # families
    if mode == TOPOLOGY_PENTODE:
        fam = {(round(p["ug1"], 1), round(p.get("ug2", 0))) for p in points}
    else:
        fam = {round(p["ug1"], 1) for p in points}
    note(f"{mode}: {len(points)} points in {len(fam)} families; "
         f"Ia {min(p['ia'] for p in points):.2f}..{max(p['ia'] for p in points):.2f} mA")
    dump_families(points, f"{mode}_families")
    return points


def dump_families(points, name):
    rows = {}
    for p in points:
        key = f"ug1={p['ug1']:.2f} ug2={p.get('ug2', 0):.0f}" if "ug2" in p else f"ug1={p['ug1']:.2f}"
        rows.setdefault(key, []).append((round(p["ua"], 1), round(p["ia"], 3),
                                         round(p.get("ug2", 0.0), 1), round(p.get("ig2", 0.0), 3)))
    (OUT / f"{name}.txt").write_text(
        "\n".join(f"{k}: {v}" for k, v in sorted(rows.items())), encoding="utf-8")


# ── display modes ──

def tab_index(w, widget):
    return w.plot_tabs.indexOf(widget)


def show_tab(w, page):
    w.plot_tabs.setCurrentIndex(w.plot_tabs.indexOf(page))
    pump(0.25)


def disp_shot(w, mode, name, page, plot):
    show_tab(w, page)
    pump(0.2)
    shot(page, f"{mode}_disp_{name}")
    f = plot_facts(plot)
    save_facts(f"{mode}_disp_{name}", f)
    return f


def display_modes(w, mode, points, prefix=None):
    CASE["tag"] = f"{mode}/display"
    m = prefix or mode
    pages = {}
    for i in range(w.plot_tabs.count()):
        pages[w.plot_tabs.tabText(i)] = w.plot_tabs.widget(i)
    note(f"{m}: plot tabs {list(pages)}")
    w.load_line_cb.setChecked(False)
    pump(0.2)
    # 2D: Ug2 as colour (default) / as series, legend, limits
    w.ug2_mode_color.setChecked(True)
    pump(0.3)
    f = disp_shot(w, m, "2d_ug2color", w.plot, w.plot)
    note(f"{m}: 2D colour legend={f['legend'][:14]} items={len(f['items'])}")
    w.ug2_mode_series.setChecked(True)
    pump(0.3)
    f = disp_shot(w, m, "2d_ug2series", w.plot, w.plot)
    note(f"{m}: 2D series legend={f['legend'][:14]} items={len(f['items'])}")
    cov, missing = coverage(points, drawn_points(w.plot))
    check(missing == 0, f"2D(series) shows every measured point (missing {missing})")
    w.ug2_mode_color.setChecked(True)
    pump(0.3)
    cov, missing = coverage(points, drawn_points(w.plot))
    check(missing == 0, f"2D(colour) shows every measured point (missing {missing})")
    # Ug2 display filter (pentode)
    vals = w.ug2_display_combo.all_values()
    note(f"{m}: ug2_display values={vals} ug2_calc items="
         f"{[w.ug2_calc_combo.itemText(i) for i in range(w.ug2_calc_combo.count())]}")
    if len(vals) > 1:
        w.ug2_display_combo.set_checked_values([vals[-1]])
        w.ug2_display_combo.selectionChanged.emit()
        pump(0.3)
        f = disp_shot(w, m, "2d_ug2_only_top", w.plot, w.plot)
        sub = [p for p in points if abs(p.get("ug2", 0) - vals[-1]) < 5]
        vis = drawn_points(w.plot, visible_only=True)
        cov, missing = coverage(sub, vis)
        others = [p for p in points if abs(p.get("ug2", 0) - vals[-1]) >= 5]
        cov_o, miss_o = coverage(others, vis)
        check(missing == 0 and miss_o == len(others),
              f"Ug2 display filter {vals[-1]}: own missing {missing}, "
              f"others still visible {len(others) - miss_o}")
        w.ug2_display_combo.set_all_checked(True)
        w.ug2_display_combo.selectionChanged.emit()
        pump(0.3)
    # legend hidden
    w.legend_toggle_btn.click()
    pump(0.3)
    disp_shot(w, m, "2d_legend_hidden", w.plot, w.plot)
    w.legend_toggle_btn.click()
    pump(0.3)
    # limits: Pa, Pg2, Ua, Ia
    lamp_pa = w.pa_max_input.value()
    w.pa_max_cb.setChecked(True)
    w.pg2_max_cb.setChecked(True)
    w.ua_max_cb.setChecked(True)
    w.ia_max_limit_cb.setChecked(True)
    pump(0.4)
    f = disp_shot(w, m, "2d_limits", w.plot, w.plot)
    note(f"{m}: limits pa={lamp_pa} pg2={w.pg2_max_input.value()} ua={w.ua_max_input.value()} "
         f"ia={w.ia_max_limit_input.value()}; items={[(i['name'], i['n'], i['x'], i['y']) for i in f['items'] if i['n'] > 2 and i['symbol'] is None][:8]}")
    w.pa_max_cb.setChecked(False)
    w.pg2_max_cb.setChecked(False)
    w.ua_max_cb.setChecked(False)
    w.ia_max_limit_cb.setChecked(False)
    pump(0.3)
    # line width
    w.plot_line_width.setValue(3.0)
    pump(0.3)
    disp_shot(w, m, "2d_linewidth3", w.plot, w.plot)
    w.plot_line_width.setValue(1.5 if w.plot_line_width.minimum() <= 1.5 else w.plot_line_width.minimum())
    pump(0.3)

    # Transfer views
    tr_page = w.transfer_plot.parentWidget()
    for i in range(w.transfer_view_combo.count()):
        w.transfer_view_combo.setCurrentIndex(i)
        pump(0.3)
        mode_key = w.transfer_view_combo.currentData()
        f = disp_shot(w, m, f"transfer_{mode_key}", tr_page, w.transfer_plot)
        note(f"{m}: transfer {mode_key}: ua checked={w.transfer_ua_combo.checked_values()} "
             f"visible items={sum(1 for it in f['items'] if it['visible'])}/{len(f['items'])} "
             f"axes={f['bottom']}/{f['left']}")
    w.transfer_view_combo.setCurrentIndex(w.transfer_view_combo.findData(TRANSFER_VIEW_DATASHEET))
    pump(0.2)

    # Contour, Gm/Rp/mu, Pa map; per Ug2 calc level when there are levels
    calc_items = [w.ug2_calc_combo.itemText(i) for i in range(w.ug2_calc_combo.count())]
    levels = calc_items if calc_items else [None]
    gm_page = w.gm_plot.parentWidget()
    while gm_page is not None and w.plot_tabs.indexOf(gm_page) < 0:
        gm_page = gm_page.parentWidget()
    for lvl in levels:
        if lvl is not None:
            w.ug2_calc_combo.setCurrentIndex(w.ug2_calc_combo.findText(lvl))
            pump(0.5)
        suffix = f"_ug2_{safe(lvl)}" if lvl is not None else ""
        f = disp_shot(w, m, f"contour{suffix}", w.contour_plot, w.contour_plot)
        note(f"{m}: contour{suffix} images={f['images']} axes={f['bottom']}/{f['left']}")
        w.right_heatmap_combo.setCurrentIndex(0)
        pump(0.3)
        f = disp_shot(w, m, f"gm_rp{suffix}", gm_page, w.gm_plot)
        fr = plot_facts(w.rp_plot)
        save_facts(f"{m}_disp_rp{suffix}", fr)
        note(f"{m}: gm{suffix} images={f['images']}; rp images={fr['images']}")
        w.right_heatmap_combo.setCurrentIndex(1)
        pump(0.3)
        disp_shot(w, m, f"gm_mu{suffix}", gm_page, w.gm_plot)
        fm = plot_facts(w.mu_plot)
        save_facts(f"{m}_disp_mu{suffix}", fm)
        note(f"{m}: mu{suffix} images={fm['images']}")
        w.right_heatmap_combo.setCurrentIndex(0)
        f = disp_shot(w, m, f"pa_map{suffix}", w.pa_map_plot, w.pa_map_plot)
        note(f"{m}: pa_map{suffix} images={f['images']}")
    if calc_items:
        w.ug2_calc_combo.setCurrentIndex(w.ug2_calc_combo.findText(calc_items[-1]))
        pump(0.4)
    # Pa map with Pa max
    w.pa_max_cb.setChecked(True)
    pump(0.4)
    disp_shot(w, m, "pa_map_with_pamax", w.pa_map_plot, w.pa_map_plot)
    w.pa_max_cb.setChecked(False)
    pump(0.3)
    # colour map + lock
    w.heatmap_cmap_combo.setCurrentIndex(w.heatmap_cmap_combo.findText("plasma"))
    pump(0.4)
    disp_shot(w, m, "gm_plasma", gm_page, w.gm_plot)
    before = plot_facts(w.gm_plot)["images"]
    w.heatmap_lock_cb.setChecked(True)
    pump(0.3)
    if len(calc_items) > 1:
        w.ug2_calc_combo.setCurrentIndex(w.ug2_calc_combo.findText(calc_items[0]))
        pump(0.5)
        after = plot_facts(w.gm_plot)["images"]
        disp_shot(w, m, "gm_locked_other_ug2", gm_page, w.gm_plot)
        note(f"{m}: lock: levels before={before and before[0]['levels']} after "
             f"(other Ug2)={after and after[0]['levels']} data={after and after[0]['finite_range']}")
        check(bool(before and after and before[0]["levels"] == after[0]["levels"]),
              "colour-bar lock keeps the Gm scale across Ug2 levels")
        w.ug2_calc_combo.setCurrentIndex(w.ug2_calc_combo.findText(calc_items[-1]))
        pump(0.4)
    w.heatmap_lock_cb.setChecked(False)
    w.heatmap_cmap_combo.setCurrentIndex(w.heatmap_cmap_combo.findText("viridis"))
    pump(0.3)

    # Curves: every Y × X
    cv_page = w.curves_plot.parentWidget()
    ys = [w.curves_y_combo.itemText(i) for i in range(w.curves_y_combo.count())]
    xs = [w.curves_x_combo.itemText(i) for i in range(w.curves_x_combo.count())]
    curves_rows = []
    for x in xs:
        w.curves_x_combo.setCurrentIndex(w.curves_x_combo.findText(x))
        for y in ys:
            w.curves_y_combo.setCurrentIndex(w.curves_y_combo.findText(y))
            pump(0.25)
            f = disp_shot(w, m, f"curves_{safe(y)}_vs_{safe(x)}", cv_page, w.curves_plot)
            vis = [it for it in f["items"] if it["visible"]]
            yr = ([min(i["y"][0] for i in vis), max(i["y"][1] for i in vis)] if vis else None)
            xr = ([min(i["x"][0] for i in vis), max(i["x"][1] for i in vis)] if vis else None)
            curves_rows.append((y, x, len(vis), xr, yr, f["title"], f["left"], f["left_units"],
                                f["bottom"], len(f["legend"])))
    (OUT / f"{m}_curves_table.txt").write_text(
        "\n".join(repr(r) for r in curves_rows), encoding="utf-8")
    note(f"{m}: curves combos done ({len(curves_rows)})")
    w.curves_x_combo.setCurrentIndex(0)
    w.curves_y_combo.setCurrentIndex(0)
    pump(0.2)


# ── model fits through the dialog ──

FIT_REQUEST = {"type": None, "radio": "fit"}


def _drive_model_dialog(dlg) -> int:
    kind = FIT_REQUEST["type"]
    idx = dlg.model_type_combo.findData(kind)
    dlg.model_type_combo.setCurrentIndex(idx)
    if FIT_REQUEST["radio"] == "fit":
        dlg.fit_radio.setChecked(True)
    if ARGS.platform == "native":
        dlg.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    dlg.show()
    pump(0.2)
    shot(dlg, f"fitdlg_{CASE['tag'].replace('/', '_')}_before")
    FIT_REQUEST["topology"] = dlg._get_topology()
    FIT_REQUEST["grid_ug2_track"] = dlg._ug2_track
    t0 = time.perf_counter()
    dlg._on_accept()
    FIT_REQUEST["seconds"] = time.perf_counter() - t0
    FIT_REQUEST["fit_info"] = dlg.fit_info.text()
    FIT_REQUEST["alerts"] = [fitted_model_alert(label, model) for model, _grid, label in dlg.results_multi()]
    FIT_REQUEST["model"] = dlg._result_model
    shot(dlg, f"fitdlg_{CASE['tag'].replace('/', '_')}_after")
    accepted = dlg._result_model is not None
    dlg.close()
    return int(QDialog.DialogCode.Accepted if accepted else QDialog.DialogCode.Rejected)


EXEC_HANDLERS["ModelDialog"] = _drive_model_dialog


def fit(w, mode, kind, tag_suffix=""):
    CASE["tag"] = f"{mode}/fit_{kind}{tag_suffix}"
    FIT_REQUEST.clear()
    FIT_REQUEST.update({"type": kind, "radio": "fit"})
    sids_before = set(w.plot_mgr.series_models)
    n_warn = len(WARN_RECORDS)
    w.lamp_calc_combo.setCurrentIndex(w.lamp_calc_combo.findData(0))
    t0 = time.perf_counter()
    w._show_model_dialog()
    pump(0.4)
    new_sids = sorted(set(w.plot_mgr.series_models) - sids_before)
    info = {"kind": kind, "topology": FIT_REQUEST.get("topology"),
            "grid_ug2_track": FIT_REQUEST.get("grid_ug2_track"),
            "fit_info": FIT_REQUEST.get("fit_info"), "alerts": FIT_REQUEST.get("alerts"),
            "seconds": round(time.perf_counter() - t0, 1), "new_sids": new_sids,
            "labels": {s: w.plot_mgr.series_labels.get(s) for s in new_sids},
            "indicator": w.warning_indicator.text() if w.warning_indicator.isVisible() else "",
            "indicator_tip": w.warning_indicator.toolTip(),
            "log_warnings": [r for r in WARN_RECORDS[n_warn:]]}
    model = FIT_REQUEST.get("model")
    if model is not None:
        info["model_type"] = getattr(model, "model_type", None)
        info["model_topology"] = getattr(model, "topology", None)
        info["model_name"] = getattr(model, "name", None)
    SUMMARY["fits"][f"{mode}/{kind}{tag_suffix}"] = info
    save_facts(f"{mode}_fit_{kind}{tag_suffix}", info)
    note(f"{mode}: fit {kind}{tag_suffix}: {str(info['fit_info'])[:300]!r} sids={new_sids} "
         f"topology={info['topology']}")
    show_tab(w, w.plot)
    pump(0.3)
    shot(w.plot.parentWidget().parentWidget(), f"{mode}_fit_{kind}{tag_suffix}_2d")
    save_facts(f"{mode}_fit_{kind}{tag_suffix}_2d", plot_facts(w.plot))
    return new_sids, model


# ── amplifier ──

def set_stage(w, circuit, *, ub=300.0, ra=None, bias=-8.0, swing=0.0, ra_dc=None, raa=None,
              pp_ra_dc=None, rk=None, rl=None, resistor=0.0, supply=0.0, bypass=False,
              hd=None, ul_tap=0.0, cathode=0.0, sources=None):
    p = w.amp_control_panel
    p._block_signals = True
    try:
        p.circuit_combo.setCurrentIndex(p.circuit_combo.findData(circuit))
        p.ub_spin.setValue(ub)
        if ra is not None:
            p.ra_spin.setValue(ra)
        if ra_dc is not None:
            p.xfmr_ra_dc_spin.setValue(ra_dc)
        if raa is not None:
            p.pp_raa_spin.setValue(raa)
        if pp_ra_dc is not None:
            p.pp_ra_dc_spin.setValue(pp_ra_dc)
        if rk is not None:
            p.cf_rk_spin.setValue(rk)
        if rl is not None:
            p.cf_rl_spin.setValue(rl)
        p.ug1_spin.setValue(bias)
        p.swing_spin.setValue(swing)
        p.screen_resistor_spin.setValue(resistor)
        p.screen_supply_spin.setValue(supply)
        p.screen_bypass_cb.setChecked(bypass)
        p.windings.ul_tap_spin.setValue(ul_tap)
        p.windings.cathode_winding_spin.setValue(cathode)
        if hd is not None:
            p.hd_method_combo.setCurrentIndex(p.hd_method_combo.findData(hd))
        if sources is not None:
            items = [(p.data_source_combo.model().item(r).data(Qt.ItemDataRole.UserRole),
                      p.data_source_combo.model().item(r).text())
                     for r in range(p.data_source_combo.model().rowCount())]
            p.data_source_combo.set_string_items(items, checked_keys=sources)
        p._update_circuit_widgets()
        p.windings.tell_the_other_forms()
        p._update_screen_feed_widgets()
    finally:
        p._block_signals = False


def _num(v):
    if isinstance(v, (int, float, np.floating)):
        return round(float(v), 4)
    return v


def compact(d, keys=None):
    if not d:
        return d
    out = {}
    for k, v in d.items():
        if keys and k not in keys:
            continue
        if isinstance(v, (list, tuple)) and len(v) > 12:
            out[k] = f"<{len(v)} items>"
        elif isinstance(v, dict):
            out[k] = {kk: _num(vv) for kk, vv in v.items()
                      if not isinstance(vv, (list, tuple, dict)) or len(str(vv)) < 200}
        elif isinstance(v, np.ndarray):
            out[k] = f"<array {v.shape}>"
        else:
            out[k] = _num(v)
    return out


def analyse(w, tag, *, shoot=False):
    CASE["tag"] = tag
    n_warn = len(WARN_RECORDS)
    n_dlg = len(DIALOGS)
    started = time.perf_counter()
    err = None
    try:
        w.amplifier.update()
    except Exception:  # noqa: BLE001
        err = traceback.format_exc()
        note(f"EXCEPTION {tag}:\n{err}")
    pump(0.45)
    dt = time.perf_counter() - started
    res = w.amplifier.result
    html = w.amp_control_panel.results_label.text()
    text = html_to_text(html)
    info_line = w.load_line_info.text() if w.load_line_info.isVisibleTo(w) else ""
    c = w.working_line
    xs, ys = c._line_item.getData()
    ix, iy = c._isect_item.getData()
    qx, qy = c._q_item.getData()
    labels = [lbl.textItem.toPlainText() for lbl in c._labels]
    rec = {"tag": tag, "seconds": round(dt, 2), "exception": err,
           "error": getattr(res, "error", None), "text": text, "info_line": info_line,
           "indicator": w.warning_indicator.text() if w.warning_indicator.isVisibleTo(w) else "",
           "indicator_tip": w.warning_indicator.toolTip() if w.warning_indicator.isVisibleTo(w) else "",
           "log_warnings": WARN_RECORDS[n_warn:], "dialogs": DIALOGS[n_dlg:],
           "line": None if xs is None else [len(xs), _num(np.min(xs)) if len(xs) else None,
                                            _num(np.max(xs)) if len(xs) else None,
                                            _num(np.min(ys)) if len(xs) else None,
                                            _num(np.max(ys)) if len(xs) else None],
           "markers": [] if ix is None else [(_num(a), _num(b)) for a, b in zip(ix, iy)],
           "q": None if qx is None or not len(qx) else (_num(qx[0]), _num(qy[0])),
           "labels": labels, "params": None, "sources": {}}
    if res is not None and res.params is not None:
        p = res.params
        rec["params"] = {k: _num(getattr(p, k)) for k in (
            "circuit", "ub", "ra", "ug1_bias", "half_swing", "hd_method", "sources", "series_id",
            "ul_tap", "cathode_winding", "screen_resistor", "screen_supply", "screen_bypass",
            "ra_dc", "cf_rk", "cf_rl", "pp_raa", "pp_ra_dc", "ug2_filter")
            if hasattr(p, k)}
    if res is not None:
        for name, sr in (res.per_source or {}).items():
            rec["sources"][name] = {
                "method_used": sr.method_used, "dist_error": sr.dist_error,
                "warnings": sr.warnings,
                "dist": compact(sr.dist, ("thd", "hd2", "hd3", "hd4", "hd5", "pout_mw", "pout_fund_mw",
                                          "ua_0", "ia_0", "half_swing", "method", "method_used",
                                          "gain", "iq_per_tube", "manual_swing_clamped",
                                          "insufficient_signal", "anode_beyond_scan_v")),
                "stage": compact(sr.stage), "headroom": compact(sr.headroom),
                "pa_avg": compact(sr.pa_avg), "windings": compact(sr.windings),
                "follower": compact(sr.follower), "screen_feed": compact(sr.screen_feed),
                "sweep_amp": len(sr.sweep_amp or []), "sweep_ra": len(sr.sweep_ra or []),
                "sweep_settled": len(sr.sweep_amp_settled or []),
                WARN_MODEL_FALLBACK: sr.model_fallback,
            }
        if res.pp_dist:
            rec["pp_dist"] = compact(res.pp_dist, ("thd", "hd2", "hd3", "hd5", "pout_mw",
                                                   "pout_fund_mw", "iq_per_tube", "ua_0", "ia_0",
                                                   "method", "method_used", "half_swing",
                                                   "anode_beyond_scan_v",
                                                   "anode_beyond_scan_significant"))
        rec["pp_dist_error"] = res.pp_dist_error
        wl = res.working_line
        if wl is not None:
            rec["wl"] = {"method_used": wl.method_used, "hd_error": wl.hd_error, "error": wl.error,
                         "q": (_num(wl.q_ua), _num(wl.q_ia)),
                         "pp_line_source": getattr(wl, "pp_line_source", None),
                         "hd": compact(wl.hd, ("thd", "hd2", "hd3", "pout_mw", "ua_0", "ia_0"))}
    # amp-tab plots
    tab = w.amplifier_tab
    for nm, pw in (("thd_pout", tab.thd_pout_plot), ("hd_ra", tab.hd_ra_plot)):
        f = plot_facts(pw)
        rec[f"plot_{nm}"] = {"legend": f["legend"], "items": [(i["name"], i["n"], i["x"], i["y"])
                                                               for i in f["items"]],
                             "axes": (f["bottom"], f["left"])}
    rec["plot_thd_pout_vb2"] = []
    for it in tab.thd_pout_plot.power_view.addedItems:
        if hasattr(it, "getData"):
            x, y = it.getData()
            if x is not None and len(x):
                rec["plot_thd_pout_vb2"].append((len(x), _num(min(x)), _num(max(x)),
                                                 _num(np.nanmin(y)), _num(np.nanmax(y))))
    SUMMARY["amp"].append(rec)
    append_json_line(OUT / "amp_cases.jsonl", rec, default=str)
    st = "EXC" if err else (rec["error"] or "ok")
    srcs = {k: (v["method_used"], v["dist_error"],
                (v["dist"] or {}).get("thd"), (v["dist"] or {}).get("pout_mw"))
            for k, v in rec["sources"].items()}
    note(f"[{tag}] {st} {dt:.1f}s srcs={srcs} pp={rec.get('pp_dist') and (rec['pp_dist'].get('thd'), rec['pp_dist'].get('pout_mw'))}")
    if shoot:
        amp_pictures(w, tag)
    return res, rec


def amp_pictures(w, tag):
    name = tag.replace("/", "_")
    p = w.amp_control_panel
    shot(p.results_label, f"{name}_results")
    show_tab(w, w.amplifier_tab)
    pump(0.2)
    shot(w.amplifier_tab, f"{name}_ampplots")
    show_tab(w, w.plot)
    pump(0.3)
    shot(w.plot.parentWidget().parentWidget(), f"{name}_2d")
    shot(w, f"{name}_window")


def amp_matrix(w, mode, source_sets, *, shoot_set=()):
    p = w.amp_control_panel
    w.left_tabs.setCurrentIndex(1)
    w.load_line_cb.setChecked(True)
    if mode in UG2_CALC:
        idx = w.ug2_calc_combo.findText(f"{UG2_CALC[mode]:g}")
        if idx >= 0:
            w.ug2_calc_combo.setCurrentIndex(idx)
    pump(0.3)
    avail = [p.data_source_combo.model().item(r).data(Qt.ItemDataRole.UserRole)
             for r in range(p.data_source_combo.model().rowCount())]
    note(f"{mode}: data sources offered {avail}; series {[p.source_combo.itemText(i) for i in range(p.source_combo.count())]}")
    p.source_combo.setCurrentIndex(p.source_combo.findData(0))
    for src_tag, sources in source_sets:
        for circuit in CIRCUITS:
            for hd in HD_METHODS:
                stage = dict(STAGES[mode][circuit])
                tag = f"{mode}/amp/{src_tag}/{circuit}/{hd}"
                set_stage(w, circuit, hd=hd, sources=sources, **stage)
                analyse(w, tag, shoot=(src_tag, circuit, hd) in shoot_set)


def run_mode(w, mode):
    cfg = MODES[mode]
    points = None
    if "scan" in PARTS:
        if mode == "track" and "leak" in PARTS:
            # arm the NEXT run while this one is measuring: independent Ug2,
            # other Ua range, other name -- none of it may reach this run
            def during(win):
                CASE["tag"] = "track/scan_armed"
                win.ug2_sweep_radio.setChecked(True)
                win.ug2_start.setValue(200.0)
                win.ug2_stop.setValue(250.0)
                win.ua_stop.setValue(200.0)
                win.zone_ug2.setValue(200.0)
                note("track: armed next run mid-scan (Ug2 sweep 200-250, Ua stop 200)")
            points = run_scan(w, mode, during=during)
        else:
            points = run_scan(w, mode)
    if not points:
        return
    if "display" in PARTS:
        display_modes(w, mode, points)
    if "amp" in PARTS:
        # no model yet: measurements only
        shoot = {("meas", c, HD_METHOD_AUTO) for c in CIRCUITS}
        amp_matrix(w, mode, [("meas", ["measurements"])], shoot_set=shoot)
    models = {}
    if "fit" in PARTS:
        if mode == "track" and "leak" in PARTS:
            # the radio still says "Ug2 sweep" (armed for the next run): which
            # topology does the fit take for this triode-connected scan?
            sids, model = fit(w, mode, MODEL_TYPE_KOREN, tag_suffix="_radio_sweep")
            if sids:
                w.plot_mgr.clear_series(sids)
                w.plot_mgr.render_all()
                pump(0.3)
            w.ug2_track_radio.setChecked(True)
            pump(0.2)
        for kind in (MODEL_TYPE_KOREN, MODEL_TYPE_DEMPWOLF, MODEL_TYPE_REEFMAN):
            sids, model = fit(w, mode, kind)
            models[kind] = (sids, model)
        # overlay pen styles with models on the plot
        w.load_line_cb.setChecked(False)
        for i in range(w.overlay_pen_style.count()):
            w.overlay_pen_style.setCurrentIndex(i)
            pump(0.3)
            disp_shot(w, mode, f"2d_models_penstyle{i}", w.plot, w.plot)
        w.overlay_pen_style.setCurrentIndex(0)
        # every Ug2 colour/series with models
        w.ug2_mode_series.setChecked(True)
        pump(0.3)
        disp_shot(w, mode, "2d_models_ug2series", w.plot, w.plot)
        w.ug2_mode_color.setChecked(True)
        pump(0.3)
        # heatmaps with the model series as calc source
        for sid in sorted(w.plot_mgr.series_models):
            w.lamp_calc_combo.setCurrentIndex(w.lamp_calc_combo.findData(sid))
            pump(0.4)
            lbl = safe(w.lamp_calc_combo.currentText())[:30]
            gm_page = w.gm_plot.parentWidget()
            while gm_page is not None and w.plot_tabs.indexOf(gm_page) < 0:
                gm_page = gm_page.parentWidget()
            disp_shot(w, mode, f"gm_calc_model_sid{sid}", gm_page, w.gm_plot)
            disp_shot(w, mode, f"contour_calc_model_sid{sid}", w.contour_plot, w.contour_plot)
            note(f"{mode}: calc source sid {sid} = {lbl}")
        w.lamp_calc_combo.setCurrentIndex(w.lamp_calc_combo.findData(0))
        pump(0.3)
        # transfer/curves with models
        tr_page = w.transfer_plot.parentWidget()
        disp_shot(w, mode, "transfer_with_models", tr_page, w.transfer_plot)
        disp_shot(w, mode, "curves_with_models", w.curves_plot.parentWidget(), w.curves_plot)
    if "amp" in PARTS and models:
        best = BEST_MODEL[mode]
        shoot = {(f"model_{best}", c, HD_METHOD_AUTO) for c in CIRCUITS}
        shoot |= {("all", CIRCUIT_SE_XFMR, HD_METHOD_AUTO), ("all", CIRCUIT_PP, HD_METHOD_AUTO)}
        amp_matrix(w, mode, [(f"model_{best}", [best]),
                             ("all", ["measurements", MODEL_TYPE_KOREN, MODEL_TYPE_DEMPWOLF, MODEL_TYPE_REEFMAN])],
                   shoot_set=shoot)
        # the other two models: one circuit pass each (auto)
        for kind in (MODEL_TYPE_KOREN, MODEL_TYPE_DEMPWOLF, MODEL_TYPE_REEFMAN):
            if kind == best:
                continue
            for circuit in CIRCUITS:
                set_stage(w, circuit, hd=HD_METHOD_AUTO, sources=[kind], **STAGES[mode][circuit])
                analyse(w, f"{mode}/amp/model_{kind}/{circuit}/auto")
    if "extra" in PARTS:
        extras(w, mode)


def extras(w, mode):
    st = STAGES[mode]
    if mode == TOPOLOGY_TRIODE:
        # cathode winding on measured curves (no model): measurements only
        for circuit in (CIRCUIT_SE_XFMR, CIRCUIT_PP):
            for hd in (HD_METHOD_AUTO, HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV):
                set_stage(w, circuit, hd=hd, sources=["measurements"], cathode=10.0, **st[circuit])
                analyse(w, f"{mode}/extra/cathode10_meas/{circuit}/{hd}",
                        shoot=(hd == HD_METHOD_AUTO))
        # same with the model
        for circuit in (CIRCUIT_SE_XFMR, CIRCUIT_PP):
            set_stage(w, circuit, hd=HD_METHOD_AUTO, sources=[MODEL_TYPE_KOREN], cathode=10.0, **st[circuit])
            analyse(w, f"{mode}/extra/cathode10_koren/{circuit}/auto", shoot=True)
        # screen tap on a triode (should not act)
        set_stage(w, CIRCUIT_SE_XFMR, hd=HD_METHOD_AUTO, sources=["measurements"], ul_tap=40.0,
                  **st[CIRCUIT_SE_XFMR])
        analyse(w, f"{mode}/extra/ultap40_meas/se_xfmr/auto")
        set_stage(w, CIRCUIT_SE, hd=HD_METHOD_AUTO, sources=["measurements"], resistor=22.0,
                  **st[CIRCUIT_SE])
        analyse(w, f"{mode}/extra/screenR22_meas/se/auto")
    else:
        best = BEST_MODEL[mode]
        cases = [
            ("ultap43", dict(ul_tap=43.0)),
            ("cathode10", dict(cathode=10.0)),
            ("ultap43_cathode10", dict(ul_tap=43.0, cathode=10.0)),
            ("screenR22_nocap", dict(resistor=22.0, bypass=False)),
            ("screenR22_cap", dict(resistor=22.0, bypass=True)),
            ("screenR2_nocap_supply250", dict(resistor=2.0, bypass=False, supply=250.0)),
        ]
        for name, kw in cases:
            for circuit in (CIRCUIT_SE_XFMR, CIRCUIT_PP, CIRCUIT_SE):
                if "ultap" in name or "cathode" in name:
                    if circuit == CIRCUIT_SE:
                        continue
                for src_tag, sources in (("meas", ["measurements"]), (best, [best])):
                    set_stage(w, circuit, hd=HD_METHOD_AUTO, sources=sources, **kw,
                              **st[circuit])
                    shoot_it = (src_tag == best and circuit != CIRCUIT_SE) or (
                        src_tag == "meas" and circuit == CIRCUIT_PP)
                    analyse(w, f"{mode}/extra/{name}_{src_tag}/{circuit}/auto", shoot=shoot_it)
        # windings on cf: not applicable
        set_stage(w, CIRCUIT_CF, hd=HD_METHOD_AUTO, sources=[best], resistor=22.0,
                  **st[CIRCUIT_CF])
        analyse(w, f"{mode}/extra/screenR22_{best}/cf/auto")


def leak_after_triode(w):
    """After the triode analysis: the user picks the next tube type."""
    CASE["tag"] = "leak/lamp_switch"
    w.lamp_combo.setCurrentIndex(w.lamp_combo.findText("EL84"))
    pump(0.5)
    st = STAGES["triode"][CIRCUIT_SE_XFMR]
    set_stage(w, CIRCUIT_SE_XFMR, hd=HD_METHOD_AUTO, sources=["measurements"], **st)
    analyse(w, "leak/triode_data_EL84_selected/se_xfmr/meas", shoot=True)
    set_stage(w, CIRCUIT_SE_XFMR, hd=HD_METHOD_AUTO, sources=[MODEL_TYPE_KOREN], **st)
    analyse(w, "leak/triode_data_EL84_selected/se_xfmr/koren", shoot=True)
    w.load_line_cb.setChecked(False)
    pump(0.3)
    show_tab(w, w.plot)
    shot(w.plot.parentWidget().parentWidget(), "leak_triode_data_EL84_selected_2d")
    save_facts("leak_triode_data_EL84_selected_2d", plot_facts(w.plot))
    gm_page = w.gm_plot.parentWidget()
    while gm_page is not None and w.plot_tabs.indexOf(gm_page) < 0:
        gm_page = gm_page.parentWidget()
    disp_shot(w, "leak", "triode_data_EL84_selected_gm", gm_page, w.gm_plot)
    disp_shot(w, "leak", "triode_data_EL84_selected_curves", w.curves_plot.parentWidget(),
              w.curves_plot)


def leak_models_across_scans(w, old_model_sids):
    """A new scan with the previous tube's fitted models still on the plot."""
    CASE["tag"] = "leak/models_across"
    pm = w.plot_mgr
    note(f"leak: series after new scan {pm.series_labels}; models {list(pm.series_models)}")
    show_tab(w, w.plot)
    w.load_line_cb.setChecked(False)
    pump(0.3)
    shot(w.plot.parentWidget().parentWidget(), "leak_pentode_scan_with_old_models_2d")
    save_facts("leak_pentode_scan_with_old_models_2d", plot_facts(w.plot))
    p = w.amp_control_panel
    avail = [(p.data_source_combo.model().item(r).data(Qt.ItemDataRole.UserRole),
              p.data_source_combo.model().item(r).text())
             for r in range(p.data_source_combo.model().rowCount())]
    note(f"leak: data sources offered for the fresh pentode scan: {avail}")
    # fit Koren on the fresh pentode scan; which Koren does the engine use?
    sids, new_model = fit(w, TOPOLOGY_PENTODE, MODEL_TYPE_KOREN, tag_suffix="_with_old_models")
    used = w.amp_engine._lookup_model(MODEL_TYPE_KOREN, w.amp_control_panel.params_snapshot())
    avail = [(p.data_source_combo.model().item(r).data(Qt.ItemDataRole.UserRole),
              p.data_source_combo.model().item(r).text())
             for r in range(p.data_source_combo.model().rowCount())]
    check(used is new_model,
          f"engine 'koren' source uses the fit of the fresh scan (used={getattr(used, 'name', used)!r}, "
          f"new={getattr(new_model, 'name', new_model)!r}, offered={avail})")
    st = STAGES["pentode"][CIRCUIT_SE_XFMR]
    w.left_tabs.setCurrentIndex(1)
    w.load_line_cb.setChecked(True)
    idx = w.ug2_calc_combo.findText("250")
    if idx >= 0:
        w.ug2_calc_combo.setCurrentIndex(idx)
    set_stage(w, CIRCUIT_SE_XFMR, hd=HD_METHOD_AUTO, sources=[MODEL_TYPE_KOREN], **st)
    analyse(w, "leak/pentode_scan_koren_source_with_old_triode_model/se_xfmr", shoot=True)
    # clean up: drop the old tube's series, keep the fresh scan and its fit
    pm.clear_series(list(old_model_sids) + list(sids))
    pm.invalidate_cache()
    pm.refresh_lamp_combos()
    pm.refresh_ug2_combos(pm.points)
    pm.render_all()
    pump(0.4)
    note(f"leak: after cleanup series {pm.series_labels}")


def _src_state(w):
    p = w.amp_control_panel
    return {"items": [(p.source_combo.itemData(i), p.source_combo.itemText(i))
                      for i in range(p.source_combo.count())],
            "current": (p.source_combo.currentData(), p.source_combo.currentText()),
            "data_sources": [(p.data_source_combo.model().item(r).data(Qt.ItemDataRole.UserRole),
                              p.data_source_combo.model().item(r).text(),
                              p.data_source_combo.model().item(r).checkState() == Qt.CheckState.Checked)
                             for r in range(p.data_source_combo.model().rowCount())]}


def follow_up(w):
    """Targeted reproductions of what the main run suggested."""
    from lm19.amplifier import find_intersections
    from lm19.amplifier.loadlines import ResistiveLoadLine

    sel_parts = os.environ.get("FOLLOW", "F1,F2,F3,F5,F6").split(",")
    if "F2b" in sel_parts:
        follow_f2b(w)
        return
    # F1: the Source combo after a fit, as a user meets it (no manual pick)
    CASE["tag"] = "follow/F1"
    pts = run_scan(w, TOPOLOGY_PENTODE)
    idx = w.ug2_calc_combo.findText("250")
    w.ug2_calc_combo.setCurrentIndex(idx)
    pump(0.3)
    w.left_tabs.setCurrentIndex(1)
    w.load_line_cb.setChecked(True)
    note(f"F1 before fit: {_src_state(w)}")
    st = dict(ub=300.0, ra=5.0, bias=-10.0, swing=2.0)
    set_stage(w, CIRCUIT_SE, hd=HD_METHOD_5POINT, sources=["measurements"], **st)
    analyse(w, "follow/F1/before_fit/se_meas", shoot=True)
    fit(w, "follow", MODEL_TYPE_KOREN, tag_suffix="_F1")
    note(f"F1 after fit: {_src_state(w)}")
    set_stage(w, CIRCUIT_SE, hd=HD_METHOD_5POINT, sources=["measurements"], **st)
    note(f"F1 params.series_id as the panel sends it: "
         f"{w.amp_control_panel.params_snapshot().series_id}")
    analyse(w, "follow/F1/after_fit_default_source/se_meas", shoot=True)
    w.amp_control_panel.source_combo.setCurrentIndex(-1)
    analyse(w, "follow/F1/after_fit_no_source/se_meas")
    # PP: model chosen as data source vs the series' own model
    stp = dict(ub=250.0, raa=8.0, pp_ra_dc=0.1, bias=-10.0, swing=4.0)
    set_stage(w, CIRCUIT_PP, hd=HD_METHOD_AUTO, sources=[MODEL_TYPE_KOREN], **stp)
    w.amp_control_panel.source_combo.setCurrentIndex(-1)
    analyse(w, "follow/F1/pp_koren_source_no_series", shoot=True)
    w.amp_control_panel.source_combo.setCurrentIndex(0)
    analyse(w, "follow/F1/pp_koren_source_model_series", shoot=True)
    w.amp_control_panel.source_combo.setCurrentIndex(-1)

    # F3: the Ug1 = -6 V curve at Ug2 = 250 V and the resistive line
    CASE["tag"] = "follow/F3"
    sel = [p for p in pts if abs(p.get("ug2", 0) - 250) < 3]
    ll = ResistiveLoadLine(300.0, 5.0)
    try:
        isects = find_intersections(sel, ll)
        note(f"F3 find_intersections (Ug2=250, Ub 300, Ra 5k): "
             f"{[(round(i['ug1'], 1), round(i['ua'], 1), round(i['ia'], 2)) for i in isects]}")
    except Exception:  # noqa: BLE001
        note(f"F3 find_intersections failed: {traceback.format_exc()}")
    c6 = sorted([(p["ua"], p["ia"]) for p in sel if abs(p["ug1"] + 6) < 0.2])
    note(f"F3 Ug1=-6 @250 points (sorted): {c6}")
    for bias in (-6.0, -7.0):
        set_stage(w, CIRCUIT_SE, hd=HD_METHOD_5POINT, sources=["measurements"],
                  ub=300.0, ra=5.0, bias=bias, swing=1.0)
        analyse(w, f"follow/F3/se_bias{bias}", shoot=(bias == -6.0))

    # F5: Ra sweep dialog from the plot options row
    CASE["tag"] = "follow/F5"
    set_stage(w, CIRCUIT_SE, hd=HD_METHOD_5POINT, sources=["measurements"],
              ub=300.0, ra=5.0, bias=-10.0, swing=2.0)
    analyse(w, "follow/F5/se_for_ra_sweep")
    w.ra_sweep_btn.click()
    pump(0.5)

    # F2: SRK computed from a track scan, zone with data; armed vs not armed
    for armed in (False, True):
        CASE["tag"] = f"follow/F2/armed={armed}"
        w.plot_mgr.clear_all()
        w.ug2_track_radio.setChecked(True)
        w.lamp_combo.setCurrentIndex(w.lamp_combo.findText("EL84"))
        pump(0.2)

        def during(win, armed=armed):
            if armed:
                win.ug2_sweep_radio.setChecked(True)
                note("F2: armed Ug2 sweep mid-scan")

        # zone that contains measured points: Ug1 -8, Ua 250
        orig_run = run_scan

        def zone_setter():
            w.zone_ua_min.setValue(240.0)
            w.zone_ua_max.setValue(260.0)
            w.zone_ug1_min.setValue(-8.5)
            w.zone_ug1_max.setValue(-7.5)
        MODES["track"]["srk_sep"] = False
        # run_scan applies the lamp (which resets the zone) -> set the zone
        # from inside the "during" hook as well as before
        zone_setter()

        def during2(win, armed=armed):
            zone_setter()
            during(win, armed)
        orig_run(w, "track", during=during2)
        note(f"F2 armed={armed}: srk label={w.srk_label.text()!r}")
        w.ug2_track_radio.setChecked(True)
        pump(0.2)
    # F6: SRK results dialog (measured SRK) on a triode scan
    CASE["tag"] = "follow/F6"
    w.plot_mgr.clear_all()
    run_scan(w, TOPOLOGY_TRIODE)
    try:
        w.srk.show_results_dialog(w, is_triode=True)
    except Exception:  # noqa: BLE001
        note(f"F6 failed: {traceback.format_exc()}")
    pump(0.3)


def follow_f2b(w):
    """SRK computed from a triode-connected scan, zone with data, with and
    without the next run (Ug2 sweep) armed mid-scan."""
    def zone_setter():
        w.zone_ua_min.setValue(200.0)
        w.zone_ua_max.setValue(300.0)
        w.zone_ug1_min.setValue(-10.5)
        w.zone_ug1_max.setValue(-5.5)
    MODES["track"]["srk_sep"] = False
    for armed in (False, True):
        CASE["tag"] = f"follow/F2b/armed={armed}"
        w.plot_mgr.clear_all()
        w.ug2_track_radio.setChecked(True)

        def during(win, armed=armed):
            zone_setter()
            if armed:
                win.ug2_sweep_radio.setChecked(True)
                note("F2b: armed Ug2 sweep mid-scan")
        run_scan(w, "track", during=during)
        note(f"F2b armed={armed}: srk label={w.srk_label.text()!r}")
        info = SUMMARY["scans"].get("track", {})
        f = info.get("file", {})
        note(f"F2b armed={armed}: file srk={f.get('srk')} _zone={f.get('_zone')} "
             f"scan.ug2_mode={f.get('scan', {}).get('ug2_mode')}")
        w.ug2_track_radio.setChecked(True)
        pump(0.2)
    # Ra sweep dialog and SRK results dialog snapshots
    CASE["tag"] = "follow/F5"
    w.left_tabs.setCurrentIndex(1)
    w.load_line_cb.setChecked(True)
    set_stage(w, CIRCUIT_SE, hd=HD_METHOD_5POINT, sources=["measurements"],
              ub=300.0, ra=5.0, bias=-10.0, swing=3.0)
    analyse(w, "follow/F5/track_se_for_ra_sweep")
    w.ra_sweep_btn.click()
    pump(0.5)
    CASE["tag"] = "follow/F6"
    w.plot_mgr.clear_all()
    run_scan(w, TOPOLOGY_TRIODE)
    w.srk.show_results_dialog(w, is_triode=True)
    pump(0.3)


def main() -> int:
    w = build_window()
    try:
        with virtual_timebase(session) as clock:
            if not connect(w):
                return 1
            modes = [m for m in ARGS.modes.split(",") if m]
            if "follow" in PARTS:
                try:
                    follow_up(w)
                except Exception:  # noqa: BLE001
                    note(f"FOLLOW CRASHED:\n{traceback.format_exc()}")
                modes = []
            for mode in modes:
                print(f"[{mode}]", flush=True)
                try:
                    if mode == TOPOLOGY_PENTODE and "leak" in PARTS and TOPOLOGY_TRIODE in modes:
                        old = list(w.plot_mgr.series_models)
                        pts = run_scan(w, TOPOLOGY_PENTODE, clear_before=False)
                        if pts:
                            leak_models_across_scans(w, old)
                            parts_backup = set(PARTS)
                            PARTS.discard("scan")
                            # continue the pentode mode on the scan in place
                            globals()["_pentode_points"] = pts
                            run_mode_on_points(w, TOPOLOGY_PENTODE, pts)
                            PARTS.clear()
                            PARTS.update(parts_backup)
                        continue
                    run_mode(w, mode)
                    if mode == TOPOLOGY_TRIODE and "leak" in PARTS:
                        leak_after_triode(w)
                except Exception:  # noqa: BLE001
                    note(f"MODE {mode} CRASHED:\n{traceback.format_exc()}")
            note(f"{clock.now:.0f} s of simulated time")
    finally:
        (OUT / "log.txt").write_text("\n".join(LOG), encoding="utf-8")
        dump_json((OUT / "warnings.json"), WARN_RECORDS)
        dump_json((OUT / "dialogs.json"), DIALOGS)
        dump_json((OUT / "checks.json"), SUMMARY["checks"])
        w.close()
        pump(0.3)
    files = [str(p) for p in STORE.rglob("*") if p.is_file()]
    print(f"files in redirected store: {len(files)}")
    return 0


def run_mode_on_points(w, mode, points):
    """run_mode without the scan step (the scan is already in place)."""
    saved = run_scan
    globals()["run_scan"] = lambda *_a, **_k: points
    try:
        PARTS.add("scan")
        run_mode(w, mode)
    finally:
        globals()["run_scan"] = saved


if __name__ == "__main__":
    raise SystemExit(main())
