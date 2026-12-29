"""Drive the real MainWindow on PREVIOUSLY SCANNED data (copies of fixture
scans placed in a redirected store) and record what it shows.

    py tools/low_priority.py py -X utf8 tools/ui_check/loaded_check.py --only A

Everything (store, pictures, dumps) stays in tmp/ui_check/loaded/.
"""
from __future__ import annotations

import argparse
import html as html_mod
import json
import logging
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

APP = Path(__file__).resolve().parents[2]
# pictures, dumps and the redirected stores: generated output
HERE = APP / "tmp" / "ui_check" / "loaded"
HERE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP / "tools"))
from app.match_panel import MATCH_SOURCE_VISIBLE
from app.plot_manager import TRANSFER_VIEW_DATASHEET
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    CIRCUIT_SE,
    HD_METHOD_5POINT,
    HD_METHOD_AUTO,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
)
from lm19.constants import (
    MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_KOREN,
    MODEL_TYPE_REEFMAN,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.health import EMISSION_VERDICT_NA

WINDOW_W, WINDOW_H = 1536, 793
FIX = APP / "tests" / "spice_test_data" / "converted"


def dump_json(path: Path, data: object) -> None:
    """Write a record of a run. It may hold numpy numbers and paths: it
    is made plain first, then written by the project's one JSON writer."""
    write_json(path, json.loads(json.dumps(data, default=str)))


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="A")
    ap.add_argument("--sub", default="")
    return ap.parse_args()


ARGS = parse_args()
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

STORE = HERE / "store"
OUT = HERE / ("out_" + ARGS.only.replace(",", "_") + (("_" + ARGS.sub) if ARGS.sub else ""))
OUT.mkdir(parents=True, exist_ok=True)

# ── log capture (all WARNING+ records, tagged with the current case) ──
CASE = {"tag": "startup"}
LOGREC = []


class _Grab(logging.Handler):
    def emit(self, record):
        try:
            LOGREC.append({"case": CASE["tag"], "level": record.levelname,
                           "logger": record.name, "msg": record.getMessage()[:500]})
        except Exception:  # noqa: BLE001
            pass


logging.getLogger().addHandler(_Grab(level=logging.WARNING))
logging.getLogger().setLevel(logging.WARNING)

import i18n_setup  # noqa: E402
from lm19.io_utils import write_json  # noqa: E402

i18n_setup.setup("en")

from PySide6.QtCore import QItemSelectionModel, Qt  # noqa: E402
from PySide6.QtGui import QColor, QFont, QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication, QDialog, QFileDialog, QInputDialog, QMessageBox,
)

app = QApplication.instance() or QApplication([])
from app.ui_theme import app_font  # noqa: E402

app.setFont(app_font())
app.styleHints().setColorScheme(Qt.ColorScheme.Light)

# ── storage redirect: BEFORE any window exists ──
from lm19 import health_measurements, measurements  # noqa: E402

measurements._root = lambda: STORE
health_measurements._root = lambda: STORE

from i18n_setup import t  # noqa: E402

NOTES = []


def note(text: str) -> None:
    NOTES.append(f"[{CASE['tag']}] {text}")
    print("  " + text, flush=True)


from sim_gui_check import _pump  # noqa: E402

# ── dialogs: answered and recorded, nothing on the screen ──
DIALOGS = []


def _answer(kind, default):
    def handler(_parent, title, text, *args, **kwargs):
        DIALOGS.append({"case": CASE["tag"], "kind": kind, "title": title, "text": text})
        note(f"DIALOG [{kind}] {title}: {text[:300]!r}")
        return default
    return handler


QMessageBox.question = staticmethod(_answer("question", QMessageBox.StandardButton.Yes))
QMessageBox.warning = staticmethod(_answer("warning", QMessageBox.StandardButton.Ok))
QMessageBox.information = staticmethod(_answer("information", QMessageBox.StandardButton.Ok))
QMessageBox.critical = staticmethod(_answer("critical", QMessageBox.StandardButton.Ok))


def _input_double(_parent, title, label, value=0.0, *args, **kwargs):
    DIALOGS.append({"case": CASE["tag"], "kind": "getDouble", "title": title, "text": label})
    note(f"DIALOG [getDouble] {title}: {label!r} default={value}")
    return (value, False)


QInputDialog.getDouble = staticmethod(_input_double)
SAVE_PATH = {"next": None}


def _save_name(*args, **kwargs):
    p = SAVE_PATH["next"]
    note(f"DIALOG [save] -> {p}")
    return (str(p) if p else "", "")


QFileDialog.getSaveFileName = staticmethod(_save_name)
QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: ("", ""))
QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: "")

MODAL_HANDLERS = {}
DIALOG_SHOTS = []


def _exec_patch(self) -> int:
    name = type(self).__name__
    if isinstance(self, QMessageBox):
        DIALOGS.append({"case": CASE["tag"], "kind": "box", "title": self.windowTitle(),
                        "text": self.text()})
        note(f"DIALOG [box] {self.windowTitle()}: {self.text()[:300]!r}")
        return int(QMessageBox.StandardButton.Ok)
    handler = MODAL_HANDLERS.get(name)
    self.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    if handler is not None:
        return handler(self)
    # unknown modal: picture + texts, then rejected
    self.show()
    pump(0.4)
    idx = len(DIALOG_SHOTS)
    path = OUT / f"dialog_{idx:02d}_{name}.png"
    self.grab().save(str(path))
    from PySide6.QtWidgets import QLabel
    texts = [lbl.text() for lbl in self.findChildren(QLabel) if lbl.text()]
    DIALOG_SHOTS.append({"case": CASE["tag"], "class": name, "title": self.windowTitle(),
                         "png": str(path), "labels": texts})
    note(f"MODAL {name} {self.windowTitle()!r} -> {path.name}; labels={texts[:6]}")
    self.hide()
    return int(QDialog.DialogCode.Rejected)


QDialog.exec = _exec_patch
QDialog.exec_ = _exec_patch

from app import compare_matching
from PySide6.QtWidgets import QProgressDialog  # noqa: E402


class _HiddenProgress(QProgressDialog):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)


compare_matching.QProgressDialog = _HiddenProgress

import pyqtgraph as pg  # noqa: E402

from app.main_window import MainWindow  # noqa: E402
from app.model_words import fitted_model_alert  # noqa: E402
from lm19.amplifier.constants import (  # noqa: E402
    CIRCUIT_CF, CIRCUIT_PP, CIRCUIT_SE, CIRCUIT_SE_XFMR,
)


def pump(seconds: float) -> None:
    # A real run has app.exec() going, which executes deleteLater();
    # processEvents() from outside a loop does not.
    from PySide6.QtCore import QEvent
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    _pump(app, lambda: False, timeout_s=seconds)
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def wait_until(cond, timeout: float) -> bool:
    return _pump(app, cond, timeout_s=timeout)


def shot(widget, name: str) -> Path:
    path = OUT / f"{name}.png"
    pix = widget.grab()
    pix.save(str(path))
    return path


def html_to_text(h: str) -> str:
    h = re.sub(r"<br\s*/?>", "\n", h)
    h = re.sub(r"</(p|div|tr|h\d|li)>", "\n", h)
    h = re.sub(r"</td>", " | ", h)
    h = re.sub(r"<[^>]+>", "", h)
    return html_mod.unescape(h)


def dump(name: str, obj) -> None:
    dump_json((OUT / name), obj)


def montage(paths, out_name, cols=2, cell_w=760, labels=None):
    imgs = [QImage(str(p)) for p in paths]
    imgs = [i.scaledToWidth(cell_w, Qt.TransformationMode.SmoothTransformation)
            if not i.isNull() else QImage(cell_w, 40, QImage.Format.Format_RGB32) for i in imgs]
    rows = (len(imgs) + cols - 1) // cols
    row_h = []
    for r in range(rows):
        row_h.append(max(i.height() for i in imgs[r * cols:(r + 1) * cols]) + 22)
    canvas = QImage(cell_w * cols, sum(row_h), QImage.Format.Format_RGB32)
    canvas.fill(QColor("white"))
    p = QPainter(canvas)
    f = QFont()
    f.setPointSize(10)
    f.setBold(True)
    p.setFont(f)
    y = 0
    for r in range(rows):
        for c in range(cols):
            k = r * cols + c
            if k >= len(imgs):
                break
            p.setPen(QColor("darkred"))
            lab = (labels[k] if labels else Path(paths[k]).stem)
            p.drawText(c * cell_w + 4, y + 16, lab)
            p.drawImage(c * cell_w, y + 20, imgs[k])
        y += row_h[r]
    p.end()
    path = OUT / f"M_{out_name}.png"
    canvas.save(str(path))
    return path


# ── the store: copies of fixture scans, laid out as the app saves them ──

STORE_FILES = [
    # (fixture, tube_type, lamp_id, name, topology, ug2_mode, extra)
    ("triode_ecc82_datasheet.json", "ECC82", "D1", "ECC82 datasheet curves",
     TOPOLOGY_TRIODE, TOPOLOGY_TRIODE, {"srk": {"s": 2.2, "r": 7.7, "k": 17.0}, "mfg_date": "1962-05"}),
    ("triode_6N1P_nexttube.json", "6N1P", "N1", "6N1P nexttube", TOPOLOGY_TRIODE, TOPOLOGY_TRIODE, {}),
    ("pentode_EL84_ER_L1_real.json", "EL84", "ER-L1", "ER L1 pentode", TOPOLOGY_PENTODE,
     TOPOLOGY_PENTODE, {"srk": {"s": 11.3, "r": 38.0, "k": 19.5}}),
    ("pentode_EL84_ER_L2_real.json", "EL84", "ER-L2", "ER L2 pentode", TOPOLOGY_PENTODE,
     TOPOLOGY_PENTODE, {}),
    ("pentode_EL84_SOVTEK_L1_real.json", "EL84", "SOV-L1", "Sovtek L1 pentode",
     TOPOLOGY_PENTODE, TOPOLOGY_PENTODE, {}),
    ("pentode_EL84_SOVTEK_L2_real.json", "EL84", "SOV-L2", "Sovtek L2 pentode",
     TOPOLOGY_PENTODE, TOPOLOGY_PENTODE, {}),
    ("triode_EL84_ER_L1_real.json", "EL84", "ER-L1", "ER L1 triode-connected",
     TOPOLOGY_PENTODE, TOPOLOGY_TRIODE_CONNECTED, {}),
    ("triode_EL84_SOVTEK_L1_real.json", "EL84", "SOV-L1", "Sovtek L1 triode-connected",
     TOPOLOGY_PENTODE, TOPOLOGY_TRIODE_CONNECTED, {}),
    ("pentode_6F5P_P_nexttube.json", "6F5P", "P1", "6F5P pentode one screen",
     TOPOLOGY_PENTODE, TOPOLOGY_PENTODE, {}),
]
# as-is copies (no app metadata at all): the legacy/foreign path
RAW_FILES = [("triode_6F5P_PT_nexttube.json", "6F5P_PT")]


def build_store() -> dict:
    root = STORE / "measurements"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    index = {}
    for i, (fx, tube, lid, name, topo, mode, extra) in enumerate(STORE_FILES):
        src = json.loads((FIX / fx).read_text(encoding="utf-8"))
        pts = [{k: v for k, v in p.items() if k != "series_id"} for p in src["points"]]
        ua = [p["ua"] for p in pts]
        ug1 = [p["ug1"] for p in pts]
        ug2 = [p.get("ug2", 0.0) for p in pts]
        ts = f"2026-10-{10 + i:02d}T12:00:00"
        meta = {
            "timestamp": ts, "tube_type": tube, "lamp_id": lid, "name": name,
            "topology": topo,
            "scan": {
                "ua": {"start": min(ua), "stop": max(ua), "step": 10.0},
                "ug1": {"start": min(ug1), "stop": max(ug1), "step": 1.0},
                "ug2": {"start": min(ug2), "stop": max(ug2), "step": 25.0},
                "uh": 6.3, "ih": 0.0, "an": 1,
                "ug2_track_ua": mode == TOPOLOGY_TRIODE_CONNECTED,
                "ug2_mode": mode,
            },
            "points": pts,
            "_schema_version": 1,
        }
        if mode == TOPOLOGY_TRIODE_CONNECTED:
            meta["scan"]["ug2_offset"] = 0.0
        meta.update(extra)
        d = root / tube
        d.mkdir(exist_ok=True)
        fn = d / f"{lid}__{ts.replace(':', '-')}__{name.replace(' ', '_')}.json"
        dump_json(fn, meta)
        index[(lid, name)] = {"file": str(fn), "fixture": fx, "points": pts, "meta": meta}
    for fx, tube in RAW_FILES:
        d = root / tube
        d.mkdir(exist_ok=True)
        shutil.copyfile(FIX / fx, d / fx)
        src = json.loads((FIX / fx).read_text(encoding="utf-8"))
        index[("", Path(fx).stem)] = {"file": str(d / fx), "fixture": fx,
                                      "points": src["points"], "meta": src}
    return index


def build_window():
    w = MainWindow()
    w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    w.resize(WINDOW_W, WINDOW_H)
    w.show()
    pump(0.6)
    cfg = w.app_config
    cfg.ltspice_verify_dir = str(HERE / "ltspice")
    cfg.report_ask = False
    cfg.report_language = ""
    note(f"window {w.width()}x{w.height()} style={app.style().name()} platform={app.platformName()}")
    return w


def select_lamp(w, name: str) -> None:
    idx = w.lamp_combo.findText(name)
    if idx >= 0:
        w.lamp_combo.setCurrentIndex(idx)
    pump(0.2)
    note(f"lamp combo {name}: idx={idx} _is_triode={w._is_triode}")


# ── Compare helpers ──

def compare_reload(w):
    ct = w.compare_tab
    ct.files.reload()
    pump(0.2)
    return ct


def find_row(ct, lamp_id, name):
    for r, e in enumerate(ct.rows.entries):
        if e.get("lamp_id") == lamp_id and e.get("name") == name:
            return r
    raise KeyError((lamp_id, name))


def select_rows(ct, rows):
    sm = ct.table.selectionModel()
    sm.clearSelection()
    for r in rows:
        idx = ct.table.model().index(r, 0)
        sm.select(idx, QItemSelectionModel.SelectionFlag.Select
                  | QItemSelectionModel.SelectionFlag.Rows)
    pump(0.1)


def set_show(ct, rows, checked=True):
    for r in range(ct.table.rowCount()):
        it = ct.table.item(r, 0)
        want = r in rows
        it.setCheckState(Qt.CheckState.Checked if (want and checked) else Qt.CheckState.Unchecked)
    pump(0.3)


def show_on_main(w, keys):
    """Load measurement(s) as overlay series through Compare > Show on main plot."""
    ct = compare_reload(w)
    rows = [find_row(ct, lid, name) for lid, name in keys]
    select_rows(ct, rows)
    ct._show_selected_on_main_plot()
    pump(0.6)
    pm = w.plot_mgr
    note(f"show_on_main {keys}: series_labels={pm.series_labels} track={pm.series_ug2_track} "
         f"n_points={len(pm.points)} amp source items="
         f"{[w.amp_control_panel.source_combo.itemText(i) for i in range(w.amp_control_panel.source_combo.count())]}")
    w.tabs.setCurrentIndex(0)
    pump(0.2)


def series_sid(w, label_part):
    for sid, lbl in w.plot_mgr.series_labels.items():
        if label_part in lbl:
            return sid
    return None


# ── plot introspection ──

def plot_summary(pw):
    pi = pw.getPlotItem()
    out = {"title": pi.titleLabel.text if pi.titleLabel else "",
           "left": pi.getAxis("left").labelText, "left_units": pi.getAxis("left").labelUnits,
           "bottom": pi.getAxis("bottom").labelText,
           "bottom_units": pi.getAxis("bottom").labelUnits,
           "xrange": [round(v, 2) for v in pi.viewRange()[0]],
           "yrange": [round(v, 2) for v in pi.viewRange()[1]],
           "items": [], "images": [], "legend": [], "texts": []}
    for it in pi.listDataItems():
        x, y = it.getData()
        pen = it.opts.get("pen")
        try:
            style = int(pg.mkPen(pen).style().value) if pen is not None else None
        except Exception:  # noqa: BLE001
            style = str(pen)
        rec = {"name": it.name(), MATCH_SOURCE_VISIBLE: it.isVisible(), "symbol": it.opts.get("symbol"),
               "pen_style": style, "n": 0 if x is None else len(x)}
        if x is not None and len(x):
            import numpy as np
            xs = np.asarray(x, float)
            ys = np.asarray(y, float)
            ok = np.isfinite(xs) & np.isfinite(ys)
            if ok.any():
                rec.update(x=[round(float(xs[ok].min()), 2), round(float(xs[ok].max()), 2)],
                           y=[round(float(ys[ok].min()), 3), round(float(ys[ok].max()), 3)])
        out["items"].append(rec)
    for it in pi.items:
        if isinstance(it, pg.ImageItem):
            img = it.image
            if img is None:
                out["images"].append({"empty": True})
                continue
            import numpy as np
            a = np.asarray(img, float)
            fin = np.isfinite(a)
            out["images"].append({"shape": list(a.shape),
                                  "finite": int(fin.sum()),
                                  "min": round(float(a[fin].min()), 4) if fin.any() else None,
                                  "max": round(float(a[fin].max()), 4) if fin.any() else None,
                                  "levels": [round(float(v), 4) for v in (it.levels if it.levels is not None else [])]
                                  if it.levels is not None and np.ndim(it.levels) == 1 else str(it.levels),
                                  "rect": [round(v, 2) for v in (it.mapRectToParent(it.boundingRect()).getRect())]})
        if isinstance(it, pg.TextItem):
            out["texts"].append(it.textItem.toPlainText()[:60])
    if pi.legend is not None:
        try:
            out["legend"] = [lbl.text for _s, lbl in pi.legend.items]
            out["legend_visible"] = pi.legend.isVisible()
        except Exception:  # noqa: BLE001
            pass
    return out


def points_off_data(pw, pts, tol_ua=0.6, tol_ia=0.06):
    """For every symbol-drawn data item: how many plotted points are NOT a
    measured (ua, ia) point of ``pts``."""
    import numpy as np
    ref = np.array([(p["ua"], p["ia"]) for p in pts], float)
    res = []
    for it in pw.getPlotItem().listDataItems():
        if not it.opts.get("symbol"):
            continue
        x, y = it.getData()
        if x is None or not len(x):
            continue
        bad = 0
        for a, b in zip(x, y):
            d = np.abs(ref[:, 0] - a) <= tol_ua
            if not (d & (np.abs(ref[:, 1] - b) <= max(tol_ia, 0.005 * abs(b)))).any():
                bad += 1
        res.append({"name": it.name(), "n": len(x), "off_data": bad, MATCH_SOURCE_VISIBLE: it.isVisible()})
    return res


def tab_index(w, widget):
    return w.plot_tabs.indexOf(widget)


def goto_tab(w, widget_or_idx):
    idx = widget_or_idx if isinstance(widget_or_idx, int) else tab_index(w, widget_or_idx)
    w.plot_tabs.setCurrentIndex(idx)
    pump(0.4)


def right_panel(w):
    return w.plot_tabs.parentWidget()


# ── model fit through the UI dialog ──

FIT_PLAN = {"key": MODEL_TYPE_KOREN}
FITS = []


def _model_dialog_handler(dlg) -> int:
    key = FIT_PLAN["key"]
    i = dlg.model_type_combo.findData(key)
    dlg.model_type_combo.setCurrentIndex(i)
    dlg.fit_radio.setChecked(True)
    pump(0.1)
    rec = {"case": CASE["tag"], "key": key, "topology": dlg._get_topology(),
           "ug2_track": dlg._ug2_track, "is_triode": dlg._is_triode,
           "series": dlg._series_name, "n_points": len(dlg._points),
           "grid": {"ua": [dlg.ua_start.value(), dlg.ua_stop.value(), dlg.ua_step.value()],
                    "ug1": [dlg.ug1_start.value(), dlg.ug1_stop.value(), dlg.ug1_step.value()]}}
    if hasattr(dlg, "ug2_start_spin") and not dlg._ug2_track:
        rec["grid"]["ug2"] = [dlg.ug2_start_spin.value(), dlg.ug2_stop_spin.value(),
                              dlg.ug2_step_spin.value()]
    if hasattr(dlg, "ug2_offset_spin") and dlg._ug2_track:
        rec["grid"]["ug2_offset"] = dlg.ug2_offset_spin.value()
    dlg.show()
    pump(0.2)
    shot(dlg, f"fitdlg_{CASE['tag']}_{key}_before")
    t0 = time.perf_counter()
    dlg._on_accept()
    rec["fit_s"] = round(time.perf_counter() - t0, 1)
    rec["fit_info"] = dlg.fit_info.text()
    rec["alerts"] = [fitted_model_alert(label, model) for model, _grid, label in dlg.results_multi()]
    rec["result"] = int(QDialog.result(dlg))
    FITS.append(rec)
    note(f"FIT {key} on {dlg._series_name!r}: topology={rec['topology']} "
         f"ug2_track={rec['ug2_track']} -> {rec['fit_info'][:200]!r} ({rec['fit_s']} s)")
    dlg.hide()
    return int(QDialog.result(dlg))


MODAL_HANDLERS["ModelDialog"] = _model_dialog_handler

CLEAR_PLAN = {"sids": None, "all": False}


def _clear_handler(dlg) -> int:
    if CLEAR_PLAN["all"]:
        dlg._on_remove_all()
    else:
        for cb, sid in dlg._checks:
            cb.setChecked(sid in (CLEAR_PLAN["sids"] or []))
        dlg._on_remove_selected()
    note(f"ClearSeriesDialog: series offered={[(sid, cb.text()) for cb, sid in dlg._checks]} "
         f"remove={CLEAR_PLAN}")
    return int(QDialog.result(dlg))


MODAL_HANDLERS["ClearSeriesDialog"] = _clear_handler


def fit(w, sid, key):
    i = w.lamp_calc_combo.findData(sid)
    w.lamp_calc_combo.setCurrentIndex(i)
    pump(0.2)
    FIT_PLAN["key"] = key
    before = set(w.plot_mgr.series_models)
    w._show_model_dialog()
    pump(0.5)
    new = [s for s in w.plot_mgr.series_models if s not in before]
    note(f"fit {key} on sid {sid} -> new model sids {new} labels "
         f"{[w.plot_mgr.series_labels.get(s) for s in new]}")
    return new[0] if new else None


# ── amplifier helpers ──

def set_stage(w, circuit, *, ub=300.0, ra=None, bias=-8.0, swing=0.0, ra_dc=None,
              raa=None, pp_ra_dc=None, rk=None, rl=None, resistor=0.0, supply=0.0,
              bypass=False, hd=None, ul=0.0, cath=0.0, matched=True, tube_b=None):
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
        p.windings.ul_tap_spin.setValue(ul)
        p.windings.cathode_winding_spin.setValue(cath)
        p.pp_matched_check.setChecked(matched)
        if tube_b is not None:
            p.pp_tube_b_combo.setCurrentIndex(p.pp_tube_b_combo.findData(tube_b))
        if hd is not None:
            p.hd_method_combo.setCurrentIndex(p.hd_method_combo.findData(hd))
    finally:
        p._block_signals = False
    p._update_circuit_widgets()


def set_sources(w, keys):
    combo = w.amp_control_panel.data_source_combo
    combo._updating = True
    for row in range(combo._model.rowCount()):
        it = combo._model.item(row)
        k = it.data(Qt.ItemDataRole.UserRole)
        it.setCheckState(Qt.CheckState.Checked if k in keys else Qt.CheckState.Unchecked)
    combo._updating = False
    combo._update_text()


def set_series(w, sid):
    p = w.amp_control_panel
    p._block_signals = True
    p.source_combo.setCurrentIndex(p.source_combo.findData(sid))
    p._block_signals = False
    # the PP tube-B list depends on the analysed series
    w.plot_mgr._update_amplifier_tab()
    pump(0.1)


def select_ug2(w, value):
    combo = w.ug2_calc_combo
    best, best_d = -1, 1e9
    for i in range(combo.count()):
        try:
            d = abs(float(combo.itemText(i)) - value)
        except ValueError:
            continue
        if d < best_d:
            best, best_d = i, d
    if best >= 0:
        combo.setCurrentIndex(best)
    pump(0.2)
    return combo.currentText()


def _scal(d):
    if not isinstance(d, dict):
        return d
    out = {}
    for k, v in d.items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            out[k] = v
    return out


def analyse(w, tag, *, settle=0.8):
    CASE["tag"] = tag
    n_log = len(LOGREC)
    t0 = time.perf_counter()
    err = None
    try:
        w.amplifier.update()
    except Exception:  # noqa: BLE001
        err = traceback.format_exc()
        note(f"EXCEPTION {tag}: {err[-800:]}")
    pump(settle)
    dt = time.perf_counter() - t0
    res = w.amplifier.result
    html = w.amp_control_panel.results_label.text()
    text = html_to_text(html)
    rec = {"tag": tag, "secs": round(dt, 2), "exception": err,
           "error": getattr(res, "error", None) if res else None,
           "results_text": text,
           "info_line": w.load_line_info.text() if w.load_line_info.isVisibleTo(w) else "",
           "ui_warnings": {k: list(v) for k, v in w.warning_indicator.told.items()},
           "log": LOGREC[n_log:], "sources": {}}
    if res is not None:
        rec["params"] = _scal(vars(res.params)) if res.params is not None else None
        for name, sr in (res.per_source or {}).items():
            rec["sources"][name] = {
                "method_used": sr.method_used, "dist_error": sr.dist_error,
                "dist": _scal(sr.dist), "stage": _scal(sr.stage),
                "headroom": _scal(sr.headroom), "warnings": sr.warnings,
                "pa_avg": sr.pa_avg, "pg2_mw": sr.pg2_mw,
                "windings": _scal(sr.windings) if sr.windings else None,
                "screen_feed": _scal(sr.screen_feed) if sr.screen_feed else None,
                "follower": _scal(sr.follower) if sr.follower else None,
                "n_sweep_amp": len(sr.sweep_amp or []),
            }
        if res.pp_dist:
            rec["pp_dist"] = _scal(res.pp_dist)
        wl = res.working_line
        if wl is not None:
            rec["wl"] = {"poly_n": len(wl.polyline or []), "isects": len(wl.intersections or []),
                         "pp_line_source": getattr(wl, "pp_line_source", None),
                         "swing_geometry": _scal(wl.swing_geometry or {})}
    c = w.working_line
    try:
        qx, qy = c._q_item.getData()
        rec["q_marker"] = [float(qx[0]), float(qy[0])] if qx is not None and len(qx) else None
        lx, ly = c._line_item.getData()
        rec["line_n"] = 0 if lx is None else len(lx)
        if lx is not None and len(lx):
            rec["line_pts"] = [[round(float(a), 2), round(float(b), 3)] for a, b in zip(lx, ly)][:400]
        rec["marker_labels"] = [lbl.textItem.toPlainText() for lbl in c._labels]
        sx, sy = c._swing_item.getData()
        rec["swing_pts"] = ([[round(float(a), 2), round(float(b), 3)] for a, b in zip(sx, sy)]
                            if sx is not None else None)
        dx, dy = c._dc_item.getData()
        rec["dc_pts"] = ([[round(float(a), 2), round(float(b), 3)] for a, b in zip(dx, dy)][:6]
                         if dx is not None else None)
    except Exception:  # noqa: BLE001
        pass
    return res, rec


# ══════════════════════════ scenarios ══════════════════════════

def scen_A(w, index):
    """Loading through the application's own paths + Compare tab."""
    CASE["tag"] = "A_compare"
    ct = compare_reload(w)
    w.tabs.setCurrentIndex(w.tabs.indexOf(ct))
    pump(0.4)
    rows = []
    for r in range(ct.table.rowCount()):
        rows.append([(ct.table.item(r, c).text() if ct.table.item(r, c) else "")
                     for c in range(ct.table.columnCount())])
    header = [ct.table.horizontalHeaderItem(c).text() for c in range(ct.table.columnCount())]
    details = []
    for r in range(ct.table.rowCount()):
        select_rows(ct, [r])
        details.append({"row": r, "lamp": ct.details.lamp.text(), "name": ct.details.name.text(),
                        "points": ct.details.points.text(), "ua": ct.details.ua.text(),
                        "ug1": ct.details.ug1.text(), "ug2": ct.details.ug2.text(),
                        "ug2_visible": not ct.details.ug2.isHidden(),
                        "heater": ct.details.heater.text(), "zone": ct.details.zone.text(),
                        "srk": ct.details.srk.text(),
                        "file_points": len(ct.rows.entries[r].get("points", [])),
                        "path": ct.rows.entries[r].get("path")})
    dump("A_table.json", {"header": header, "rows": rows, "details": details})
    for r in rows:
        note("ROW " + " | ".join(r))
    shot(ct, "A01_compare_table")
    # Show 4 EL84 pentodes
    pent = [find_row(ct, "ER-L1", "ER L1 pentode"), find_row(ct, "ER-L2", "ER L2 pentode"),
            find_row(ct, "SOV-L1", "Sovtek L1 pentode"), find_row(ct, "SOV-L2", "Sovtek L2 pentode")]
    set_show(ct, pent)
    shot(ct, "A02_compare_4pentodes")
    dump("A02_plot.json", plot_summary(ct.curves.plot))
    # Ug2 filter: only two levels
    levels = sorted(ct.curves.levels.checked)
    note(f"compare ug2 levels: {levels}")
    for u in levels:
        ct.curves.levels.checked[u] = u in levels[-2:]
    ct._draw()
    pump(0.3)
    shot(ct, "A03_compare_ug2_filter_top2")
    dump("A03_plot.json", plot_summary(ct.curves.plot))
    ct.curves.levels.check_all(True)
    # Mixed: triode + triode-connected + pentode + single screen + raw file
    mixed = [find_row(ct, "D1", "ECC82 datasheet curves"),
             find_row(ct, "ER-L1", "ER L1 triode-connected"),
             find_row(ct, "ER-L1", "ER L1 pentode"),
             find_row(ct, "P1", "6F5P pentode one screen")]
    set_show(ct, mixed)
    shot(ct, "A04_compare_mixed")
    dump("A04_plot.json", plot_summary(ct.curves.plot))
    # raw (as-is) file alone
    raw_rows = [r for r, e in enumerate(ct.rows.entries) if not e.get("lamp_id")
                or e.get("lamp_id") == ""]
    note(f"raw rows: {raw_rows} entries={[(ct.rows.entries[r].get('lamp_type'), ct.rows.entries[r].get('lamp_id'), ct.rows.entries[r].get('name')) for r in raw_rows]}")
    if raw_rows:
        set_show(ct, raw_rows)
        shot(ct, "A05_compare_raw_file")
        dump("A05_plot.json", plot_summary(ct.curves.plot))
    # Matching: groups among pentodes
    set_show(ct, pent)
    ct.matching.mode_combo.setCurrentIndex(ct.matching.mode_combo.findData(TOPOLOGY_PENTODE))
    CASE["tag"] = "A_match_pent"
    ct.matching.run("all")
    pump(0.5)
    summ = ct.matching.summary_text.toPlainText()
    note(f"match summary (pent): {summ[:1500]!r}")
    grp = [[ct.table.item(r, c).text() if ct.table.item(r, c) else "" for c in range(ct.table.columnCount())]
           for r in range(ct.table.rowCount())]
    dump("A06_match.json", {"summary": summ, "table": grp,
                            "hidden_cols": [ct.table.isColumnHidden(c) for c in range(ct.table.columnCount())]})
    shot(ct, "A06_compare_match_pent")
    # all modes together
    ct.matching.mode_combo.setCurrentIndex(ct.matching.mode_combo.findData("all"))
    CASE["tag"] = "A_match_all"
    ct.matching.run("all")
    pump(0.5)
    dump("A07_match_all.json", {"summary": ct.matching.summary_text.toPlainText(),
                                "table": [[ct.table.item(r, c).text() if ct.table.item(r, c) else ""
                                           for c in range(ct.table.columnCount())]
                                          for r in range(ct.table.rowCount())]})
    shot(ct, "A07_compare_match_all")
    # TC only
    ct.matching.mode_combo.setCurrentIndex(ct.matching.mode_combo.findData(TOPOLOGY_TRIODE_CONNECTED))
    CASE["tag"] = "A_match_tc"
    ct.matching.run("all")
    pump(0.3)
    dump("A08_match_tc.json", {"summary": ct.matching.summary_text.toPlainText()})
    ct.matching.clear()
    # Matching dialog for 2 checked
    CASE["tag"] = "A_match_dialog"
    set_show(ct, pent[:2])
    ct._show_matching()
    pump(0.2)
    # ── Show on main plot ──
    CASE["tag"] = "A_main1"
    select_lamp(w, "EL84")
    show_on_main(w, [("ER-L1", "ER L1 pentode")])
    pm = w.plot_mgr
    file_pts = index[("ER-L1", "ER L1 pentode")]["points"]
    rec = {"series_labels": dict(pm.series_labels), "track": dict(pm.series_ug2_track),
           "n_points": len(pm.points), "file_points": len(file_pts),
           "last_scan_meta_name": (w.records.scan or {}).get("name"),
           "lamp_combo": w.lamp_combo.currentText(), "lamp_id_panel": w.lamp_panel.lamp_id()}
    goto_tab(w, w.plot)
    shot(right_panel(w), "A10_main_ER_L1_pentode")
    rec["plot"] = plot_summary(w.plot)
    rec["off_data"] = points_off_data(w.plot, file_pts)
    dump("A10_main.json", rec)
    # replace with the TC scan
    CASE["tag"] = "A_main2"
    show_on_main(w, [("ER-L1", "ER L1 triode-connected")])
    tc_pts = index[("ER-L1", "ER L1 triode-connected")]["points"]
    goto_tab(w, w.plot)
    shot(right_panel(w), "A11_main_replaced_TC")
    rec2 = {"series_labels": dict(pm.series_labels), "track": dict(pm.series_ug2_track),
            "n_points": len(pm.points), "file_points": len(tc_pts),
            "plot": plot_summary(w.plot), "off_data_vs_tc": points_off_data(w.plot, tc_pts),
            "ug2_display_items": w.ug2_display_combo.all_values(),
            "ug2_calc_items": [w.ug2_calc_combo.itemText(i) for i in range(w.ug2_calc_combo.count())]}
    dump("A11_main.json", rec2)
    # two series together
    CASE["tag"] = "A_main3"
    show_on_main(w, [("ER-L1", "ER L1 pentode"), ("ER-L2", "ER L2 pentode")])
    goto_tab(w, w.plot)
    shot(right_panel(w), "A12_main_two_pentodes")
    dump("A12_main.json", {"labels": dict(pm.series_labels), "plot": plot_summary(w.plot),
                           "amp_src": [w.amp_control_panel.source_combo.itemText(i)
                                       for i in range(w.amp_control_panel.source_combo.count())],
                           "tube_b": [w.amp_control_panel.pp_tube_b_combo.itemText(i)
                                      for i in range(w.amp_control_panel.pp_tube_b_combo.count())]})
    # heatmap of series 1, then remove series 1 via the Clear dialog
    CASE["tag"] = "A_remove"
    sid1 = series_sid(w, "ER L1")
    sid2 = series_sid(w, "ER L2")
    w.lamp_calc_combo.setCurrentIndex(w.lamp_calc_combo.findData(sid1))
    pump(0.5)
    select_ug2(w, 249)
    goto_tab(w, w.contour_plot)
    before = plot_summary(w.contour_plot)
    shot(w.plot_tabs.currentWidget(), "A13_contour_sid1_before_remove")
    # amp analysis on series 1 before removal
    w.left_tabs.setCurrentIndex(1)
    set_series(w, sid1)
    set_stage(w, CIRCUIT_SE, ub=250, ra=5.2, bias=-7.0, swing=0.0, hd=HD_METHOD_5POINT)
    set_sources(w, ["measurements"])
    _, a_before = analyse(w, "A_remove_amp_before")
    CLEAR_PLAN["sids"] = [sid1]
    CLEAR_PLAN["all"] = False
    w._clear_all_plots()
    pump(0.6)
    after_contour = plot_summary(w.contour_plot)
    shot(w.plot_tabs.currentWidget(), "A14_contour_after_remove_sid1")
    goto_tab(w, w.plot)
    shot(right_panel(w), "A15_2d_after_remove_sid1")
    after_2d = plot_summary(w.plot)
    gm_after = plot_summary(w.gm_plot)
    w.plot_tabs.setCurrentIndex(w.plot_tabs.indexOf(w.amplifier_tab))
    pump(0.2)
    # what the amp panel / engine still hold
    eng_sids = sorted({p.get("series_id") for p in w.amp_engine._all_points})
    pm_sids = sorted({p.get("series_id") for p in pm.points})
    src_items = [(w.amp_control_panel.source_combo.itemText(i), w.amp_control_panel.source_combo.itemData(i))
                 for i in range(w.amp_control_panel.source_combo.count())]
    _, a_after = analyse(w, "A_remove_amp_after")
    dump("A13_remove.json", {"contour_before": before, "contour_after": after_contour,
                             "gm_after": gm_after, "plot2d_after": after_2d,
                             "engine_sids_after": eng_sids, "pm_sids_after": pm_sids,
                             "calc_combo_after": [(w.lamp_calc_combo.itemText(i), w.lamp_calc_combo.itemData(i))
                                                  for i in range(w.lamp_calc_combo.count())],
                             "amp_source_items_after": src_items,
                             "amp_before": a_before, "amp_after": a_after})
    note(f"after removing sid {sid1}: engine sids {eng_sids}, pm sids {pm_sids}, amp src {src_items}")
    # Clear all
    CASE["tag"] = "A_clear_all"
    CLEAR_PLAN["all"] = True
    w._clear_all_plots()
    pump(0.5)
    goto_tab(w, w.contour_plot)
    dump("A16_clear_all.json", {"contour": plot_summary(w.contour_plot), "gm": plot_summary(w.gm_plot),
                                "pa": plot_summary(w.pa_map_plot), "plot2d": plot_summary(w.plot),
                                "engine_points": len(w.amp_engine._all_points),
                                "amp_results": html_to_text(w.amp_control_panel.results_label.text())[:400]})
    shot(w.plot_tabs.currentWidget(), "A16_contour_after_clear_all")
    goto_tab(w, w.plot)
    shot(right_panel(w), "A17_2d_after_clear_all")
    w.plot_tabs.setCurrentIndex(w.plot_tabs.indexOf(w.amplifier_tab))
    pump(0.3)
    shot(w.amplifier_tab, "A18_amp_tab_after_clear_all")
    # Triode file loaded while a pentode lamp is selected
    CASE["tag"] = "A_lamp_mismatch"
    select_lamp(w, "EL84")
    show_on_main(w, [("D1", "ECC82 datasheet curves")])
    goto_tab(w, w.plot)
    shot(right_panel(w), "A19_ECC82_with_EL84_selected")
    w.left_tabs.setCurrentIndex(1)
    set_series(w, series_sid(w, "ECC82"))
    set_stage(w, CIRCUIT_SE, ub=300, ra=20, bias=-8.0, swing=0.0, hd=HD_METHOD_AUTO)
    _, mm = analyse(w, "A_lamp_mismatch_amp")
    dump("A19_mismatch.json", {"amp": mm, "ug2_calc": [w.ug2_calc_combo.itemText(i) for i in range(w.ug2_calc_combo.count())],
                               "plot": plot_summary(w.plot)})


# ── B: every display mode for each tube mode ──

TUBES = {
    "tri": (("D1", "ECC82 datasheet curves"), "ECC82"),
    "pent": (("ER-L1", "ER L1 pentode"), "EL84"),
    "pent1": (("P1", "6F5P pentode one screen"), "EL84"),
    "tc": (("ER-L1", "ER L1 triode-connected"), "EL84"),
}


def scen_B(w, index):
    which = [s for s in (ARGS.sub.split("+") if ARGS.sub else list(TUBES)) if s]
    for tm in which:
        key, lamp = TUBES[tm]
        pts = index[key]["points"]
        CASE["tag"] = f"B_{tm}_load"
        select_lamp(w, lamp)
        show_on_main(w, [key])
        pm = w.plot_mgr
        sid = series_sid(w, key[1])
        rec = {"key": key, "lamp": lamp, "sid": sid, "track": dict(pm.series_ug2_track),
               "ug2_display": w.ug2_display_combo.all_values(),
               "ug2_calc": [w.ug2_calc_combo.itemText(i) for i in range(w.ug2_calc_combo.count())],
               "views": {}}
        pics = []

        def snap(name, widget_for_tab, grab_widget=None, extra_check=True):
            CASE["tag"] = f"B_{tm}_{name}"
            goto_tab(w, widget_for_tab)
            gw = grab_widget or w.plot_tabs.currentWidget()
            p = shot(gw, f"B_{tm}_{name}")
            pics.append(p)
            pw = widget_for_tab if isinstance(widget_for_tab, pg.PlotWidget) else None
            return p

        # 2D, Ug2 as colour (default) and as series
        w.ug2_mode_color.setChecked(True)
        pump(0.4)
        snap("2d_color", w.plot, right_panel(w))
        rec["views"]["2d_color"] = {"plot": plot_summary(w.plot), "off": points_off_data(w.plot, pts)}
        w.ug2_mode_series.setChecked(True)
        pump(0.4)
        snap("2d_series", w.plot, right_panel(w))
        rec["views"]["2d_series"] = {"plot": plot_summary(w.plot), "off": points_off_data(w.plot, pts)}
        # one Ug2 level displayed
        vals = w.ug2_display_combo.all_values()
        if len(vals) > 1:
            w.ug2_display_combo.set_checked_values([vals[-1]])
            w.ug2_display_combo.selectionChanged.emit()
            pump(0.4)
            snap("2d_series_one_ug2", w.plot, right_panel(w))
            rec["views"]["2d_one_ug2"] = {"plot": plot_summary(w.plot), "shown": vals[-1]}
            w.ug2_display_combo.set_all_checked(True)
            w.ug2_display_combo.selectionChanged.emit()
            pump(0.3)
        w.ug2_mode_color.setChecked(True)
        pump(0.3)
        # limits + legend + style
        for cb in (w.pa_max_cb, w.pg2_max_cb, w.ua_max_cb, w.ia_max_limit_cb):
            cb.setChecked(True)
        w.overlay_pen_style.setCurrentIndex(1)
        w.plot_line_width.setValue(2.5)
        pump(0.5)
        snap("2d_limits_style", w.plot, right_panel(w))
        rec["views"]["2d_limits"] = {"plot": plot_summary(w.plot),
                                     "pa_max": w.pa_max_input.value(), "pg2_max": w.pg2_max_input.value(),
                                     "ua_max": w.ua_max_input.value(), "ia_max": w.ia_max_limit_input.value()}
        for cb in (w.pa_max_cb, w.pg2_max_cb, w.ua_max_cb, w.ia_max_limit_cb):
            cb.setChecked(False)
        w.overlay_pen_style.setCurrentIndex(0)
        w.plot_line_width.setValue(1.5)
        w._toggle_legend()
        pump(0.3)
        rec["views"]["legend_hidden"] = plot_summary(w.plot).get("legend_visible")
        w._toggle_legend()
        pump(0.2)
        # Transfer: 4 views
        for i in range(w.transfer_view_combo.count()):
            w.transfer_view_combo.setCurrentIndex(i)
            pump(0.4)
            mode = w.transfer_view_combo.itemData(i)
            snap(f"transfer_{mode}", w.plot_tabs.widget(1))
            rec["views"][f"transfer_{mode}"] = {
                "plot": plot_summary(w.transfer_plot),
                "ua_checked": w.transfer_ua_combo.checked_values(),
                "ua_all": w.transfer_ua_combo.all_values()}
        w.transfer_view_combo.setCurrentIndex(w.transfer_view_combo.findData(TRANSFER_VIEW_DATASHEET) if w.transfer_view_combo.findData(TRANSFER_VIEW_DATASHEET) >= 0 else 1)
        # heatmaps per Ug2 calc level (first, last)
        calc_items = [w.ug2_calc_combo.itemText(i) for i in range(w.ug2_calc_combo.count())]
        levels = [calc_items[-1]] if calc_items else [None]
        if len(calc_items) > 1:
            levels = [calc_items[0], calc_items[-1]]
        for lv in levels:
            if lv is not None:
                w.ug2_calc_combo.setCurrentIndex(w.ug2_calc_combo.findText(lv))
                pump(0.6)
            tagl = EMISSION_VERDICT_NA if lv is None else lv.replace(".", "p")
            snap(f"contour_{tagl}", w.contour_plot)
            rec["views"][f"contour_{tagl}"] = plot_summary(w.contour_plot)
            w.right_heatmap_combo.setCurrentIndex(0)
            pump(0.3)
            snap(f"gm_rp_{tagl}", w.plot_tabs.widget(3))
            rec["views"][f"gm_{tagl}"] = plot_summary(w.gm_plot)
            rec["views"][f"rp_{tagl}"] = plot_summary(w.rp_plot)
            w.right_heatmap_combo.setCurrentIndex(1)
            pump(0.3)
            snap(f"gm_mu_{tagl}", w.plot_tabs.widget(3))
            rec["views"][f"mu_{tagl}"] = plot_summary(w.mu_plot)
            w.right_heatmap_combo.setCurrentIndex(0)
            snap(f"pa_map_{tagl}", w.pa_map_plot)
            rec["views"][f"pa_{tagl}"] = plot_summary(w.pa_map_plot)
        # colour map + lock
        w.heatmap_lock_cb.setChecked(True)
        pump(0.2)
        locked_levels = plot_summary(w.gm_plot)["images"]
        if len(calc_items) > 1:
            w.ug2_calc_combo.setCurrentIndex(0)
            pump(0.6)
        w.heatmap_cmap_combo.setCurrentIndex(w.heatmap_cmap_combo.findText("plasma"))
        pump(0.5)
        snap("gm_rp_locked_plasma", w.plot_tabs.widget(3))
        rec["views"]["lock"] = {"locked_at": locked_levels, "after_switch": plot_summary(w.gm_plot)["images"]}
        w.heatmap_lock_cb.setChecked(False)
        w.heatmap_cmap_combo.setCurrentIndex(0)
        pump(0.3)
        # Curves: Y over X=Ua; and Ia over Ug1, Ig2/Ug2
        curves_tab = w.curves_plot.parentWidget()
        for yv, xv in (("Gm", "Ua"), ("Rp", "Ua"), ("mu", "Ua"), ("Ia", "Ug1"), ("Ig2", "Ua"),
                       ("Pa", "Ua"), ("Pig2", "Ug2"), ("Ia/Ig2", "Ua"), ("Gm", "Ug1"), ("Ia", "Ug2")):
            nm = f"curves_{yv.replace('/', '_')}_{xv}"
            CASE["tag"] = f"B_{tm}_{nm}"
            if tm == "pent1" and "Ig2" in yv and ARGS.sub.endswith("safe"):
                rec["views"][nm] = {"skipped": "ig2 null in file crashes the process"}
                continue
            try:
                w.curves_y_combo.setCurrentIndex(w.curves_y_combo.findText(yv))
                w.curves_x_combo.setCurrentIndex(w.curves_x_combo.findText(xv))
                pump(0.4)
                snap(nm, curves_tab)
                rec["views"][nm] = plot_summary(w.curves_plot)
            except Exception:  # noqa: BLE001
                err = traceback.format_exc()
                note(f"EXCEPTION in curves view {nm}: {err[-600:]}")
                rec["views"][nm] = {"exception": err}
        w.curves_y_combo.setCurrentIndex(0)
        w.curves_x_combo.setCurrentIndex(0)
        dump(f"B_{tm}.json", rec)
        # montages for viewing
        two_d = [p for p in pics if "_2d" in p.stem]
        montage(two_d, f"B_{tm}_2d", cols=2)
        tr = [p for p in pics if "transfer" in p.stem]
        montage(tr, f"B_{tm}_transfer", cols=2)
        hm = [p for p in pics if any(s in p.stem for s in ("contour", "gm_", "pa_map"))]
        montage(hm, f"B_{tm}_heatmaps", cols=2)
        cv = [p for p in pics if "curves" in p.stem]
        montage(cv, f"B_{tm}_curves", cols=3, cell_w=600)


# ── C: model fits on loaded data + overlay ──

def scen_C(w, index):
    which = [s for s in (ARGS.sub.split("+") if ARGS.sub else list(TUBES)) if s]
    for tm in which:
        key, lamp = TUBES[tm]
        CASE["tag"] = f"C_{tm}"
        select_lamp(w, lamp)
        show_on_main(w, [key])
        sid = series_sid(w, key[1])
        keys = (MODEL_TYPE_KOREN, MODEL_TYPE_DEMPWOLF, MODEL_TYPE_REEFMAN) if tm in ("pent", "tri", "tc") else (MODEL_TYPE_KOREN,)
        for mk in keys:
            CASE["tag"] = f"C_{tm}_{mk}"
            msid = fit(w, sid, mk)
            if msid is None:
                continue
            goto_tab(w, w.plot)
            shot(right_panel(w), f"C_{tm}_{mk}_2d_overlay")
            summ = plot_summary(w.plot)
            dump(f"C_{tm}_{mk}.json", {"plot": summ, "labels": dict(w.plot_mgr.series_labels),
                                       "track": dict(w.plot_mgr.series_ug2_track),
                                       "models": {s: type(m).__name__ + ":" + getattr(m, "topology", "?")
                                                  for s, m in w.plot_mgr.series_models.items()},
                                       "amp_sources": w.amp_control_panel.data_source_combo.all_values(),
                                       "ui_warnings": {k: list(v) for k, v in w.warning_indicator.told.items()}})
            # heatmaps on the model series
            w.lamp_calc_combo.setCurrentIndex(w.lamp_calc_combo.findData(msid))
            pump(0.6)
            goto_tab(w, w.plot_tabs.widget(3))
            shot(w.plot_tabs.currentWidget(), f"C_{tm}_{mk}_gm_rp_modelseries")
            w.lamp_calc_combo.setCurrentIndex(w.lamp_calc_combo.findData(sid))
            pump(0.3)
        # the TC scan with the scan-setup radio switched the other way
        if tm == "tc":
            CASE["tag"] = "C_tc_radio_track"
            w.ug2_track_radio.setChecked(True)
            pump(0.2)
            fit(w, sid, MODEL_TYPE_KOREN)
            w.ug2_sweep_radio.setChecked(True)
            pump(0.2)
    dump("C_fits.json", FITS)


# ── D: amplifier matrix ──

STAGES = {
    "tri": {CIRCUIT_SE: dict(ub=300, ra=20, bias=-8.0),
            CIRCUIT_SE_XFMR: dict(ub=250, ra=10, ra_dc=0.3, bias=-8.0),
            CIRCUIT_CF: dict(ub=250, rk=10, rl=47, bias=-6.0),
            CIRCUIT_PP: dict(ub=250, raa=16, pp_ra_dc=0.3, bias=-10.0)},
    "pent": {CIRCUIT_SE: dict(ub=250, ra=5.2, bias=-7.0),
             CIRCUIT_SE_XFMR: dict(ub=250, ra=5.2, ra_dc=0.2, bias=-7.0),
             CIRCUIT_CF: dict(ub=250, rk=1.0, rl=10, bias=-7.0),
             CIRCUIT_PP: dict(ub=300, raa=8, pp_ra_dc=0.2, bias=-10.0)},
    "pent1": {CIRCUIT_SE: dict(ub=250, ra=2.0, bias=-16.0),
              CIRCUIT_SE_XFMR: dict(ub=200, ra=2.0, ra_dc=0.1, bias=-16.0),
              CIRCUIT_CF: dict(ub=250, rk=1.0, rl=10, bias=-16.0),
              CIRCUIT_PP: dict(ub=250, raa=4, pp_ra_dc=0.1, bias=-18.0)},
    "tc": {CIRCUIT_SE: dict(ub=250, ra=5.0, bias=-8.0),
           CIRCUIT_SE_XFMR: dict(ub=250, ra=3.5, ra_dc=0.2, bias=-8.0),
           CIRCUIT_CF: dict(ub=250, rk=1.0, rl=10, bias=-6.0),
           CIRCUIT_PP: dict(ub=250, raa=6, pp_ra_dc=0.2, bias=-11.0)},
}
UG2_SELECT = {"pent": 249, "pent1": 200}


def prepare_tube(w, tm, index, *, model=MODEL_TYPE_KOREN):
    key, lamp = TUBES[tm]
    select_lamp(w, lamp)
    show_on_main(w, [key])
    sid = series_sid(w, key[1])
    msid = fit(w, sid, model) if model else None
    if tm in UG2_SELECT:
        note(f"ug2 calc -> {select_ug2(w, UG2_SELECT[tm])}")
    w.left_tabs.setCurrentIndex(1)
    w.load_line_cb.setChecked(True)
    set_series(w, sid)
    return sid, msid


def scen_D(w, index):
    which = [s for s in (ARGS.sub.split("+") if ARGS.sub else list(TUBES)) if s]
    results = []
    for tm in which:
        CASE["tag"] = f"D_{tm}_prep"
        sid, msid = prepare_tube(w, tm, index)
        mtype = MODEL_TYPE_KOREN
        for circ, stage in STAGES[tm].items():
            for hd in (HD_METHOD_AUTO, HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT):
                for srcname, srcs in (("meas", ["measurements"]), ("model", [mtype]),
                                      ("all", ["measurements", mtype])):
                    tag = f"D_{tm}_{circ}_{hd}_{srcname}"
                    set_stage(w, circ, hd=hd, **stage)
                    set_sources(w, srcs)
                    _, rec = analyse(w, tag, settle=0.5)
                    rec.update(tube=tm, circuit=circ, hd=hd, src=srcname)
                    results.append(rec)
                    s0 = next(iter(rec["sources"].values()), {}) if rec["sources"] else {}
                    d = s0.get("dist") or {}
                    note(f"{tag}: err={rec['error']} method={s0.get('method_used')} "
                         f"thd={d.get('thd')} pout={d.get('pout_mw')} warn="
                         f"{[x.get('code') for x in (s0.get('warnings') or [])]} ({rec['secs']}s)")
                # one picture set per circuit with all sources on auto
                if hd == HD_METHOD_AUTO:
                    pass
            set_stage(w, circ, hd=HD_METHOD_AUTO, **stage)
            set_sources(w, ["measurements", mtype])
            _, rec = analyse(w, f"D_{tm}_{circ}_pics", settle=1.2)
            results.append(dict(rec, tube=tm, circuit=circ, hd=HD_METHOD_AUTO, src="all_pics"))
            w.plot_tabs.setCurrentIndex(w.plot_tabs.indexOf(w.amplifier_tab))
            pump(0.4)
            a = shot(w.amplifier_tab, f"D_{tm}_{circ}_amp_plots")
            goto_tab(w, w.plot)
            b = shot(right_panel(w), f"D_{tm}_{circ}_2d")
            c = shot(w.amp_control_panel.results_label, f"D_{tm}_{circ}_results")
            montage([a, b], f"D_{tm}_{circ}", cols=2, cell_w=900)
        dump(f"D_{tm}.json", results)
        results = []


# ── E: windings, screen resistor, mismatched pair, triode cathode winding ──

def scen_E(w, index):
    out = []

    def run(tag, **kw):
        set_stage(w, **kw)
        _, rec = analyse(w, tag, settle=0.8)
        out.append(rec)
        s0 = next(iter(rec["sources"].values()), {}) if rec["sources"] else {}
        d = s0.get("dist") or {}
        note(f"{tag}: err={rec['error']} method={s0.get('method_used')} thd={d.get('thd')} "
             f"pout={d.get('pout_mw')} pp={ (rec.get('pp_dist') or {}).get('thd')} warn="
             f"{[x.get('code') for x in (s0.get('warnings') or [])]}")
        return rec

    # pentode EL84 with Koren
    CASE["tag"] = "E_prep"
    sid, msid = prepare_tube(w, "pent", index)
    pp = dict(circuit=CIRCUIT_PP, ub=300, raa=8, pp_ra_dc=0.2, bias=-10.0, swing=8.0)
    xf = dict(circuit=CIRCUIT_SE_XFMR, ub=250, ra=5.2, ra_dc=0.2, bias=-7.0, swing=5.0)
    se = dict(circuit=CIRCUIT_SE, ub=250, ra=5.2, bias=-7.0, swing=4.0)
    for srcname, srcs in (("meas", ["measurements"]), ("model", [MODEL_TYPE_KOREN])):
        set_sources(w, srcs)
        for nm, st in ((CIRCUIT_PP, pp), ("xf", xf)):
            run(f"E_pent_{nm}_{srcname}_ul43", hd=HD_METHOD_AUTO, ul=43.0, **st)
            run(f"E_pent_{nm}_{srcname}_ulneg20", hd=HD_METHOD_AUTO, ul=-20.0, **st)
            run(f"E_pent_{nm}_{srcname}_cath10", hd=HD_METHOD_AUTO, cath=10.0, **st)
            run(f"E_pent_{nm}_{srcname}_ul43_cath10", hd=HD_METHOD_AUTO, ul=43.0, cath=10.0, **st)
        for nm, st in ((CIRCUIT_SE, se), ("xf", xf), (CIRCUIT_PP, pp)):
            run(f"E_pent_{nm}_{srcname}_rg2_22_nocap", hd=HD_METHOD_AUTO, resistor=22.0, **st)
            run(f"E_pent_{nm}_{srcname}_rg2_22_cap", hd=HD_METHOD_AUTO, resistor=22.0, bypass=True, **st)
        run(f"E_pent_cf_{srcname}_rg2_22", hd=HD_METHOD_AUTO, resistor=22.0,
            **dict(circuit=CIRCUIT_CF, ub=250, rk=1.0, rl=10, bias=-7.0, swing=4.0))
    # cathode-winding forms: same winding entered three ways
    set_sources(w, [MODEL_TYPE_KOREN])
    p = w.amp_control_panel
    for nm, st in ((CIRCUIT_PP, pp), ("xf", xf)):
        p.windings.cathode_form_combo.setCurrentIndex(0)
        pump(0.1)
        r0 = run(f"E_form_{nm}_turns10", hd=HD_METHOD_DFT, cath=10.0, **st)
        forms = []
        for fi in range(p.windings.cathode_form_combo.count()):
            p.windings.cathode_form_combo.setCurrentIndex(fi)
            pump(0.2)
            forms.append({"form": p.windings.cathode_form_combo.itemData(fi),
                          "label": p.windings.cathode_form_combo.itemText(fi),
                          "value": p.windings.cathode_winding_spin.value(),
                          "load": p.windings.load_field.value(),
                          "info": p.windings.windings_info_label.text()})
            CASE["tag"] = f"E_form_{nm}_form{fi}"
            _, rec = analyse(w, f"E_form_{nm}_form{fi}", settle=0.8)
            rec["form_state"] = forms[-1]
            out.append(rec)
            s0 = next(iter(rec["sources"].values()), {})
            note(f"form {forms[-1]}: thd={(s0.get('dist') or {}).get('thd')} "
                 f"pout={(s0.get('dist') or {}).get('pout_mw')} beta={(s0.get('windings') or {}).get('beta')}")
        shot(p.windings, f"E_form_{nm}_widget")
        p.windings.cathode_form_combo.setCurrentIndex(0)
        p.windings.cathode_winding_spin.setValue(0.0)
        pump(0.2)
    # pictures for UL + cathode winding pp on model
    run("E_pent_pp_model_ul43_cath10_pics", hd=HD_METHOD_AUTO, ul=43.0, cath=10.0, **pp)
    w.plot_tabs.setCurrentIndex(w.plot_tabs.indexOf(w.amplifier_tab))
    pump(0.4)
    a = shot(w.amplifier_tab, "E_pp_ul_cath_amp")
    goto_tab(w, w.plot)
    b = shot(right_panel(w), "E_pp_ul_cath_2d")
    c = shot(w.amp_control_panel.results_label, "E_pp_ul_cath_results")
    run("E_pent_xf_model_rg2cap_pics", hd=HD_METHOD_AUTO, resistor=22.0, bypass=True, **xf)
    w.plot_tabs.setCurrentIndex(w.plot_tabs.indexOf(w.amplifier_tab))
    pump(0.4)
    a2 = shot(w.amplifier_tab, "E_xf_rg2cap_amp")
    c2 = shot(w.amp_control_panel.results_label, "E_xf_rg2cap_results")
    # mismatched pair: ER-L1 + ER-L2, measurements and model
    CASE["tag"] = "E_mismatch_prep"
    select_lamp(w, "EL84")
    show_on_main(w, [("ER-L1", "ER L1 pentode"), ("ER-L2", "ER L2 pentode")])
    s1 = series_sid(w, "ER L1")
    s2 = series_sid(w, "ER L2")
    select_ug2(w, 249)
    w.left_tabs.setCurrentIndex(1)
    set_series(w, s1)
    note(f"tube B items: {[(p.pp_tube_b_combo.itemText(i), p.pp_tube_b_combo.itemData(i)) for i in range(p.pp_tube_b_combo.count())]}")
    set_sources(w, ["measurements"])
    for hd in (HD_METHOD_AUTO, HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT):
        run(f"E_mis_meas_{hd}", hd=hd, matched=False, tube_b=s2, **pp)
    run("E_mis_meas_matched_ref", hd=HD_METHOD_AUTO, matched=True, **pp)
    w.plot_tabs.setCurrentIndex(w.plot_tabs.indexOf(w.amplifier_tab))
    set_stage(w, hd=HD_METHOD_AUTO, matched=False, tube_b=s2, **pp)
    _, rr = analyse(w, "E_mis_pics", settle=1.2)
    out.append(rr)
    shot(w.amplifier_tab, "E_mis_amp")
    goto_tab(w, w.plot)
    shot(right_panel(w), "E_mis_2d")
    shot(w.amp_control_panel.results_label, "E_mis_results")
    # fit both, mismatch with model source; also model-source ambiguity
    k1 = fit(w, s1, MODEL_TYPE_KOREN)
    k2 = fit(w, s2, MODEL_TYPE_KOREN)
    set_series(w, s2)
    set_sources(w, [MODEL_TYPE_KOREN])
    run("E_ambig_s2_koren_src", hd=HD_METHOD_DFT, matched=True, **se)
    set_sources(w, ["measurements"])
    set_series(w, k2)
    run("E_ambig_k2series_meas_src", hd=HD_METHOD_DFT, matched=True, **se)
    set_series(w, k1)
    run("E_ambig_k1series_meas_src", hd=HD_METHOD_DFT, matched=True, **se)
    set_series(w, s1)
    set_sources(w, [MODEL_TYPE_KOREN])
    for hd in (HD_METHOD_AUTO, HD_METHOD_DFT):
        run(f"E_mis_model_{hd}", hd=hd, matched=False, tube_b=s2, **pp)
    # triode with a cathode winding on measured curves (no model)
    CASE["tag"] = "E_tri_prep"
    select_lamp(w, "ECC82")
    show_on_main(w, [("D1", "ECC82 datasheet curves")])
    st = series_sid(w, "ECC82")
    w.left_tabs.setCurrentIndex(1)
    set_series(w, st)
    set_sources(w, ["measurements"])
    for hd in (HD_METHOD_AUTO, HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV):
        run(f"E_tri_xf_cath10_{hd}", hd=hd, cath=10.0,
            **dict(circuit=CIRCUIT_SE_XFMR, ub=250, ra=10, ra_dc=0.3, bias=-8.0, swing=4.0))
        run(f"E_tri_pp_cath10_{hd}", hd=hd, cath=10.0,
            **dict(circuit=CIRCUIT_PP, ub=250, raa=16, pp_ra_dc=0.3, bias=-10.0, swing=6.0))
    run("E_tri_xf_nocath_ref", hd=HD_METHOD_5POINT,
        **dict(circuit=CIRCUIT_SE_XFMR, ub=250, ra=10, ra_dc=0.3, bias=-8.0, swing=4.0))
    run("E_tri_pp_ul_ignored", hd=HD_METHOD_5POINT, ul=43.0,
        **dict(circuit=CIRCUIT_PP, ub=250, raa=16, pp_ra_dc=0.3, bias=-10.0, swing=6.0))
    set_stage(w, hd=HD_METHOD_5POINT, cath=10.0,
              **dict(circuit=CIRCUIT_SE_XFMR, ub=250, ra=10, ra_dc=0.3, bias=-8.0, swing=4.0))
    _, rr = analyse(w, "E_tri_cath_pics", settle=1.2)
    out.append(rr)
    goto_tab(w, w.plot)
    shot(right_panel(w), "E_tri_cath_2d")
    shot(w.amp_control_panel.results_label, "E_tri_cath_results")
    dump("E.json", out)


# ── F: LTspice verification + PDF ──

def _verify_and_pdf(w, tag):
    CASE["tag"] = tag
    p = w.amp_control_panel
    w.amplifier.verifier.start()          # (the check before leaves at once)
    t0 = time.perf_counter()
    ok = wait_until(lambda: p.verify_btn.isEnabled() and w.amplifier.verifier.check.result is not None,
                    600)
    pump(0.3)
    dt = time.perf_counter() - t0
    html = p.verify_status_label.text()
    note(f"{tag}: verify done={ok} in {dt:.0f}s; table: {html_to_text(html)[:1500]!r}")
    shot(p.verify_status_label, f"{tag}_verify_table")
    res = w.amplifier.result
    results_text = html_to_text(p.results_label.text())
    pdf = OUT / f"{tag}_report.pdf"
    SAVE_PATH["next"] = pdf
    w.amplifier.report.export()
    pump(0.5)
    SAVE_PATH["next"] = None
    pdf_text = ""
    if pdf.exists():
        from PySide6.QtPdf import QPdfDocument
        doc = QPdfDocument()
        doc.load(str(pdf))
        pages = []
        for i in range(doc.pageCount()):
            pages.append(doc.getAllText(i).text())
        pdf_text = "\n\n=== page ===\n".join(pages)
        (OUT / f"{tag}_report.txt").write_text(pdf_text, encoding="utf-8")
        # first page as picture
        from PySide6.QtCore import QSize
        img = doc.render(0, QSize(1240, 1754))
        img.save(str(OUT / f"{tag}_report_p1.png"))
        if doc.pageCount() > 1:
            doc.render(1, QSize(1240, 1754)).save(str(OUT / f"{tag}_report_p2.png"))
        note(f"{tag}: PDF {pdf.stat().st_size} bytes, {doc.pageCount()} pages")
    dump(f"{tag}.json", {"verify_html": html, "verify_text": html_to_text(html),
                         "verify_secs": dt, "results_text": results_text,
                         "info_line": w.load_line_info.text(), "pdf_text": pdf_text,
                         "verify_obj": _scal(vars(w.amplifier.verifier.check.result)) if w.amplifier.verifier.check.result is not None else None})


def scen_F(w, index):
    CASE["tag"] = "F_prep"
    sid, msid = prepare_tube(w, "pent", index)
    # single-ended transformer stage, analysis on measurements (fresh Koren fit in verify)
    set_stage(w, CIRCUIT_SE_XFMR, ub=250, ra=5.2, ra_dc=0.2, bias=-7.0, swing=5.0, hd=HD_METHOD_AUTO)
    set_sources(w, [MODEL_TYPE_KOREN])
    _, rec = analyse(w, "F_xf_model", settle=1.0)
    dump("F_xf_model_analysis.json", rec)
    _verify_and_pdf(w, "F_xf_model")
    # push-pull stage on the model
    set_stage(w, CIRCUIT_PP, ub=300, raa=8, pp_ra_dc=0.2, bias=-10.0, swing=8.0, hd=HD_METHOD_AUTO)
    set_sources(w, [MODEL_TYPE_KOREN])
    _, rec = analyse(w, "F_pp_model", settle=1.0)
    dump("F_pp_model_analysis.json", rec)
    _verify_and_pdf(w, "F_pp_model")
    # push-pull on measurements (Auto verify -> fresh fit)
    if "meas" in ARGS.sub:
        set_sources(w, ["measurements"])
        _, rec = analyse(w, "F_pp_meas", settle=1.0)
        dump("F_pp_meas_analysis.json", rec)
        _verify_and_pdf(w, "F_pp_meas")
    # triode-connected SE xfmr on measurements: verify topology from the radio
    if "tc" in ARGS.sub:
        CASE["tag"] = "F_tc_prep"
        sid, msid = prepare_tube(w, "tc", index, model=None)
        set_stage(w, CIRCUIT_SE_XFMR, ub=250, ra=3.5, ra_dc=0.2, bias=-8.0, swing=4.0, hd=HD_METHOD_AUTO)
        set_sources(w, ["measurements"])
        _, rec = analyse(w, "F_tc_xf_meas", settle=1.0)
        dump("F_tc_xf_meas_analysis.json", rec)
        _verify_and_pdf(w, "F_tc_xf_meas")


def scen_DN(w, index):
    """The matrix on measurements only, with NO model fitted in the session,
    plus PP on the model series (the only way PP sees a model)."""
    which = [s for s in (ARGS.sub.split("+") if ARGS.sub else ["tc"]) if s]
    results = []
    for tm in which:
        CASE["tag"] = f"DN_{tm}_prep"
        sid, _ = prepare_tube(w, tm, index, model=None)
        for circ, stage in STAGES[tm].items():
            for hd in (HD_METHOD_AUTO, HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT):
                tag = f"DN_{tm}_{circ}_{hd}"
                set_stage(w, circ, hd=hd, **stage)
                set_sources(w, ["measurements"])
                _, rec = analyse(w, tag, settle=0.5)
                rec.update(tube=tm, circuit=circ, hd=hd, src="meas")
                results.append(rec)
            if circ in (CIRCUIT_SE_XFMR, CIRCUIT_PP):
                set_stage(w, circ, hd=HD_METHOD_AUTO, **stage)
                _, rec = analyse(w, f"DN_{tm}_{circ}_pics", settle=1.2)
                results.append(rec)
                goto_tab(w, w.plot)
                shot(right_panel(w), f"DN_{tm}_{circ}_2d")
                shot(w.amp_control_panel.results_label, f"DN_{tm}_{circ}_results")
        # PP on the model series
        if tm in ("pent", "tc"):
            CASE["tag"] = f"DN_{tm}_fit"
            msid = fit(w, sid, MODEL_TYPE_KOREN)
            if tm in UG2_SELECT:
                select_ug2(w, UG2_SELECT[tm])
            set_series(w, msid)
            set_sources(w, ["measurements"])
            for hd in (HD_METHOD_AUTO, HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT):
                set_stage(w, CIRCUIT_PP, hd=hd, **STAGES[tm][CIRCUIT_PP])
                _, rec = analyse(w, f"DN_{tm}_pp_on_model_series_{hd}", settle=0.6)
                results.append(rec)
            # and the measured series again, after the fit
            set_series(w, sid)
            set_stage(w, CIRCUIT_SE_XFMR, hd=HD_METHOD_AUTO, **STAGES[tm][CIRCUIT_SE_XFMR])
            _, rec = analyse(w, f"DN_{tm}_xf_meas_after_fit", settle=0.8)
            rec["ug2_calc_after_fit"] = [w.ug2_calc_combo.itemText(i) for i in range(w.ug2_calc_combo.count())][:12]
            rec["ug2_calc_current"] = w.ug2_calc_combo.currentText()
            results.append(rec)
    dump(f"DN_{ARGS.sub or 'tc'}.json", results)


def scen_M(w, index):
    """Mismatched pair on measured curves: where is the swing segment?"""
    out = []
    select_lamp(w, "EL84")
    show_on_main(w, [("ER-L1", "ER L1 pentode"), ("ER-L2", "ER L2 pentode")])
    s1 = series_sid(w, "ER L1")
    s2 = series_sid(w, "ER L2")
    select_ug2(w, 249)
    w.left_tabs.setCurrentIndex(1)
    w.load_line_cb.setChecked(True)
    set_series(w, s1)
    pp = dict(ub=300, raa=8, pp_ra_dc=0.2, bias=-10.0)
    for tag, kw in (("M_matched", dict(matched=True)), ("M_mis", dict(matched=False, tube_b=s2)),
                    ("M_mis_bias8", dict(matched=False, tube_b=s2, bias=-8.0)),
                    ("M_matched_bias8", dict(matched=True, bias=-8.0)),
                    ("M_matched_sw8", dict(matched=True, swing=8.0)),
                    ("M_mis_sw8_cheb", dict(matched=False, tube_b=s2, swing=8.0, hd=HD_METHOD_CHEBYSHEV))):
        st = dict(pp)
        st.update(kw)
        st.setdefault("swing", 0.0)
        st.setdefault("hd", HD_METHOD_5POINT)
        set_stage(w, CIRCUIT_PP, **st)
        _, rec = analyse(w, tag, settle=1.2)
        out.append(rec)
        note(f"{tag}: swing_pts={rec.get('swing_pts')} q={rec.get('q_marker')} geo={(rec.get('wl') or {}).get('swing_geometry')}")
        goto_tab(w, w.plot)
        w.plot.getPlotItem().enableAutoRange()
        pump(0.4)
        shot(right_panel(w), f"{tag}_2d_autorange")
    dump("M.json", out)


def scen_X(w, index):
    """Compare: Load external (one file) and Load folder."""
    ext_dir = HERE / "external"
    ext_dir.mkdir(exist_ok=True)
    for fx in ("triode_12AU7_tuparam.json", "triode_300B_curvetracedata.json"):
        shutil.copyfile(FIX / fx, ext_dir / fx)
    ct = compare_reload(w)
    n0 = len(ct.rows.entries)
    QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (str(ext_dir / "triode_300B_curvetracedata.json"), ""))
    CASE["tag"] = "X_ext"
    ct.files.load_a_file()
    pump(0.3)
    QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: str(ext_dir))
    CASE["tag"] = "X_folder"
    ct.files.load_a_folder()
    pump(0.3)
    rows = [[(ct.table.item(r, c).text() if ct.table.item(r, c) else "") for c in range(ct.table.columnCount())]
            for r in range(ct.table.rowCount())]
    for r in rows[n0:]:
        note("XROW " + " | ".join(r))
    w.tabs.setCurrentIndex(w.tabs.indexOf(ct))
    set_show(ct, list(range(n0, ct.table.rowCount())))
    shot(ct, "X_compare_external")
    select_lamp(w, "ECC82")
    select_rows(ct, [n0])
    ct._show_selected_on_main_plot()
    pump(0.5)
    goto_tab(w, w.plot)
    shot(right_panel(w), "X_main_300B")
    dump("X.json", {"rows": rows[n0:], "labels": dict(w.plot_mgr.series_labels),
                    "plot": plot_summary(w.plot)})


def scen_L(w, index):
    """A model fitted on a previously shown lamp: does it leak into the
    analysis of the next lamp through the 'Koren' data source?"""
    out = {}
    CASE["tag"] = "L_prep_tri"
    prepare_tube(w, "tri", index)
    CASE["tag"] = "L_prep_pent"
    sid, msid = prepare_tube(w, "pent", index)
    pm = w.plot_mgr
    out["models"] = {s: f"{type(m).__name__}:{getattr(m, 'topology', '?')}:{getattr(m, 'model_type', '?')}"
                     for s, m in pm.series_models.items()}
    out["labels"] = dict(pm.series_labels)
    out["src_items"] = [(w.amp_control_panel.data_source_combo._model.item(i).text(),
                         w.amp_control_panel.data_source_combo._model.item(i).data(Qt.ItemDataRole.UserRole))
                        for i in range(w.amp_control_panel.data_source_combo._model.rowCount())]
    set_stage(w, CIRCUIT_SE, ub=250, ra=5.2, bias=-7.0, swing=3.0, hd=HD_METHOD_DFT)
    set_sources(w, [MODEL_TYPE_KOREN])
    res, rec = analyse(w, "L_pent_se_koren", settle=1.0)
    params = res.params if res else None
    used = w.amp_engine._lookup_model(MODEL_TYPE_KOREN, params) if params else None
    out["used_model"] = {"is_pent_fit": used is pm.series_models.get(msid),
                         "topology": getattr(used, "topology", None),
                         "sid": next((s for s, m in pm.series_models.items() if m is used), None)}
    out["rec"] = rec
    note(f"L: models {out['models']} used for 'koren': {out['used_model']}")
    shot(w.amp_control_panel.results_label, "L_results")
    goto_tab(w, w.plot)
    shot(right_panel(w), "L_2d")
    # the same stage on the model series of THIS lamp (measurements source)
    set_series(w, msid)
    set_sources(w, ["measurements"])
    _, rec2 = analyse(w, "L_pent_se_on_own_model_series", settle=1.0)
    out["rec_own"] = rec2
    dump("L.json", out)


def scen_T(w, index):
    """Ug2 colour bar: does a triode-connected scan show one, and from what?"""
    select_lamp(w, "EL84")
    out = {}
    for i, key in enumerate([("ER-L1", "ER L1 triode-connected"), ("P1", "6F5P pentode one screen"),
                             ("ER-L1", "ER L1 triode-connected"), ("ER-L1", "ER L1 pentode"),
                             ("ER-L1", "ER L1 triode-connected")]):
        CASE["tag"] = f"T{i}"
        show_on_main(w, [key])
        goto_tab(w, w.plot)
        shot(right_panel(w), f"T{i}_{key[1].replace(' ', '_')}")
        bar = w.plot_renderer.on_2d.scale
        info = None
        if bar is not None:
            try:
                info = {MATCH_SOURCE_VISIBLE: bar.isVisible(), "levels": [float(v) for v in bar.levels()]}
            except Exception as exc:  # noqa: BLE001
                info = str(exc)
        out[f"T{i}"] = {"key": key, "bar": info}
        note(f"T{i} {key}: colorbar {info}")
    dump("T.json", out)


SCEN = {"X": scen_X, "M": scen_M, "DN": scen_DN, "L": scen_L, "T": scen_T, "A": scen_A, "B": scen_B, "C": scen_C, "D": scen_D, "E": scen_E, "F": scen_F}


def main():
    index = build_store()
    w = build_window()
    try:
        for name in ARGS.only.split(","):
            print(f"[{name}]", flush=True)
            try:
                SCEN[name](w, index)
            except Exception:  # noqa: BLE001
                note(f"SCENARIO {name} CRASHED:\n{traceback.format_exc()}")
    finally:
        (OUT / "notes.txt").write_text("\n".join(NOTES), encoding="utf-8")
        dump("dialogs.json", DIALOGS)
        dump("dialog_shots.json", DIALOG_SHOTS)
        dump("log_warnings.json", LOGREC)
        dump("fits.json", FITS)
        w.close()
        pump(0.3)
    print("done", flush=True)


if __name__ == "__main__":
    main()
