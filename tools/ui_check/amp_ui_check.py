"""Look at the Amplifier tab of the real main window.

    py tools/low_priority.py py tools/ui_check/amp_ui_check.py --locale en
    ... --platform offscreen      (default: native window, never shown)
    ... --only A,B,C              (subset of scenarios)

Pictures and text dumps go to tmp/ui_check/amp/<locale>_<platform>/.
Both measurement stores are redirected BEFORE the window is built.
"""
from __future__ import annotations

import argparse
import html as html_mod
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

APP = Path(__file__).resolve().parents[2]
# pictures, dumps and the redirected stores: generated output
HERE = APP / "tmp" / "ui_check" / "amp"
HERE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP / "tools"))
from lm19.amplifier.constants import CIRCUIT_CF, CIRCUIT_PP, CIRCUIT_SE, CIRCUIT_SE_XFMR
from lm19.constants import MODEL_TYPE_KOREN

SCREEN_W, SCREEN_H = 1536, 864
# a maximised window on a 1536x864 screen: minus taskbar and title bar
WINDOW_W, WINDOW_H = 1536, 793

EL84_REAL = APP / "tests" / "spice_test_data" / "converted" / "pentode_EL84_ER_L1_real.json"
FONT_DIR = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"


def dump_json(path: Path, data: object) -> None:
    """Write a record of a run. It may hold numpy numbers and paths: it
    is made plain first, then written by the project's one JSON writer."""
    write_json(path, json.loads(json.dumps(data, default=str)))


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--locale", default="en")
    ap.add_argument("--platform", default="native", choices=["native", "offscreen"])
    ap.add_argument("--only", default="")
    return ap.parse_args()


ARGS = parse_args()
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")
if ARGS.platform == "offscreen":
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ.setdefault("QT_QPA_FONTDIR", str(FONT_DIR))

OUT = HERE / f"{ARGS.locale}_{ARGS.platform}"
OUT.mkdir(parents=True, exist_ok=True)
STORE = HERE / "store"
STORE.mkdir(parents=True, exist_ok=True)

import i18n_setup  # noqa: E402
from lm19.io_utils import write_json  # noqa: E402

i18n_setup.setup(ARGS.locale)

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QToolTip  # noqa: E402

app = QApplication.instance() or QApplication([])
# app/main.py::configure_application, inlined: importing app.main would
# re-run its own i18n setup from config/app.json.
from app.ui_theme import app_font  # noqa: E402

app.setFont(app_font())
app.styleHints().setColorScheme(Qt.ColorScheme.Light)

# ── storage redirect: BEFORE any window exists ──
from lm19 import health_measurements, measurements  # noqa: E402

measurements._root = lambda: STORE
health_measurements._root = lambda: STORE

from i18n_setup import t  # noqa: E402

LOG = []


def note(text: str) -> None:
    LOG.append(text)
    print("  " + text, flush=True)


class _Check:
    def note(self, text):
        note("DIALOG " + text)

    def fail(self, text):
        note("FAIL " + text)


from sim_gui_check import _pump, install_dialog_answers  # noqa: E402

install_dialog_answers(_Check())

from app.main_window import MainWindow  # noqa: E402
from lm19.amplifier.constants import (  # noqa: E402
    CIRCUIT_CF, CIRCUIT_PP, CIRCUIT_SE, CIRCUIT_SE_XFMR,
)
from lm19.tube_sim import quick_pentode  # noqa: E402


def pump(seconds: float) -> None:
    _pump(app, lambda: False, timeout_s=seconds)


def shot(widget, name: str) -> Path:
    path = OUT / f"{name}.png"
    pix = widget.grab()
    pix.save(str(path))
    note(f"shot {name}: {pix.width()}x{pix.height()}")
    return path


def html_to_text(h: str) -> str:
    h = re.sub(r"<br\s*/?>", "\n", h)
    h = re.sub(r"</(p|div|tr|h\d|li)>", "\n", h)
    h = re.sub(r"</td>", " | ", h)
    h = re.sub(r"<[^>]+>", "", h)
    return html_mod.unescape(h)


def build_window():
    w = MainWindow()
    if ARGS.platform == "native":
        w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    w.resize(WINDOW_W, WINDOW_H)
    w.show()
    pump(0.5)
    ms = w.minimumSizeHint()
    note(f"window {w.width()}x{w.height()} style={app.style().name()} "
         f"platform={app.platformName()} minimumSizeHint={ms.width()}x{ms.height()} "
         f"minimumSize={w.minimumSize().width()}x{w.minimumSize().height()}")
    scr = app.primaryScreen()
    note(f"screen geometry={scr.geometry().getRect()} available={scr.availableGeometry().getRect()} "
         f"dpr={scr.devicePixelRatio()}")
    return w


def select_lamp(w, name: str) -> None:
    idx = w.lamp_combo.findText(name)
    if idx >= 0:
        w.lamp_combo.setCurrentIndex(idx)
    pump(0.1)
    note(f"lamp {name}: idx={idx} is_triode={getattr(w, '_is_triode', None)}")


def load_series(w, points, model=None, label="EL84") -> None:
    pm = w.plot_mgr
    pm.clear_all()
    pm.points = [dict(p, series_id=0) for p in points]
    pm.series_labels = {0: label}
    from app.ui_theme import SERIES_PALETTE
    pm.series_colors = {0: SERIES_PALETTE[0]}
    pm.series_ug2_track = {0: False}
    pm.series_models = {0: model} if model is not None else {}
    pm.invalidate_cache()
    pm.refresh_lamp_combos()
    pm.refresh_ug2_combos(pm.points)
    pm.render_all()
    pump(0.3)


def select_ug2(w, value: float) -> None:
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
    pump(0.1)
    note(f"ug2_calc_combo -> {combo.currentText()} "
         f"(items {[combo.itemText(i) for i in range(combo.count())]})")


def show_only_ug2(w, value: float) -> None:
    combo = w.ug2_display_combo
    vals = combo.all_values()
    pick = min(vals, key=lambda v: abs(v - value)) if vals else None
    if pick is not None:
        combo.set_checked_values([pick])
        # set_checked_values is silent by design; a user click emits this
        combo.selectionChanged.emit()
    pump(0.5)
    note(f"ug2 display -> {combo.checked_values()}")


def set_stage(w, circuit, *, ub=300.0, ra=None, bias=-8.0, swing=0.0,
              ra_dc=None, raa=None, pp_ra_dc=None, rk=None, rl=None,
              resistor=0.0, supply=0.0, bypass=False, hd=None):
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
        if hd is not None:
            p.hd_method_combo.setCurrentIndex(p.hd_method_combo.findData(hd))
    finally:
        p._block_signals = False


def analyse(w, tag: str):
    started = time.perf_counter()
    err = None
    try:
        w.amplifier.update()
    except Exception:  # noqa: BLE001 - the finding IS the exception
        err = traceback.format_exc()
        note(f"EXCEPTION in analysis {tag}:\n{err}")
    pump(1.2)          # the working-line debounce and its recompute
    dt = time.perf_counter() - started
    res = w.amplifier.result
    text = html_to_text(w.amp_control_panel.results_label.text())
    (OUT / f"{tag}_results.txt").write_text(text, encoding="utf-8")
    (OUT / f"{tag}_results.html").write_text(
        w.amp_control_panel.results_label.text(), encoding="utf-8")
    info = w.load_line_info.text() if w.load_line_info.isVisibleTo(w) else ""
    note(f"[{tag}] analysed in {dt:.1f}s; error={getattr(res, 'error', None)}; "
         f"info line: {info!r}")
    return res, text, err


def describe_result(res, tag: str) -> None:
    if res is None:
        return
    try:
        for name, sr in (res.per_source or {}).items():
            feed = sr.screen_feed
            note(f"[{tag}] source {name}: sweep_amp={len(sr.sweep_amp or [])} "
                 f"settled={len(sr.sweep_amp_settled or [])} warnings={sr.warnings}")
            if feed:
                keys = ("supply_v", "resistor_kohm", "bypassed", "screen_rest_v",
                        "settled_screen_v", "sag_v", "settled_thd",
                        "settled_pout_mw", "settled_method", "settled_unsolved")
                note(f"[{tag}]   feed: " + ", ".join(
                    f"{k}={feed.get(k)!r}" for k in keys if k in feed))
            if sr.dist:
                note(f"[{tag}]   dist: thd={sr.dist.get('thd')} "
                     f"pout_mw={sr.dist.get('pout_mw')} "
                     f"method={sr.dist.get('method_used', sr.dist.get('method'))}")
        if res.pp_dist:
            note(f"[{tag}] pp_dist: thd={res.pp_dist.get('thd')} "
                 f"pout_mw={res.pp_dist.get('pout_mw')}")
        wl = res.working_line
        if wl is not None:
            note(f"[{tag}] working_line: pp_line_source={getattr(wl, 'pp_line_source', None)} "
                 f"poly={len(wl.polyline or [])} isects={len(wl.intersections or [])}")
    except Exception:  # noqa: BLE001
        note(f"[{tag}] describe failed: {traceback.format_exc()}")


def amp_plots(w, tag: str) -> None:
    tab = w.amplifier_tab
    idx = w.plot_tabs.indexOf(tab)
    w.plot_tabs.setCurrentIndex(idx)
    pump(0.3)
    shot(tab, f"{tag}_amp_plots")
    # what the THD/Pout plot carries
    names = []
    legend = tab.thd_pout_plot.getPlotItem().legend
    if legend is not None:
        for sample, label in legend.items:
            names.append(label.text)
    note(f"[{tag}] thd_pout legend: {names}")
    vb2 = [it for it in tab.thd_pout_plot.power_view.addedItems]
    styles = []
    for it in vb2:
        pen = it.opts.get("pen") if hasattr(it, "opts") else None
        try:
            styles.append(int(pen.style().value) if pen is not None else None)
        except Exception:  # noqa: BLE001
            styles.append(str(pen))
    note(f"[{tag}] vb2 items={len(vb2)} pen styles={styles}")
    xr = []
    for item in tab.thd_pout_plot.listDataItems():
        x, _ = item.getData()
        if x is not None and len(x):
            xr.append((round(float(min(x)), 2), round(float(max(x)), 2)))
    for it in vb2:
        x = it.getData()[0] if hasattr(it, "getData") else None
        if x is not None and len(x):
            xr.append(("vb2", round(float(min(x)), 2), round(float(max(x)), 2)))
    note(f"[{tag}] x ranges: {xr}")


def plot2d(w, tag: str) -> None:
    idx = w.plot_tabs.indexOf(w.plot)
    w.plot_tabs.setCurrentIndex(idx)
    pump(1.2)
    right = w.plot_tabs.parentWidget()
    shot(right, f"{tag}_2d")
    c = w.working_line
    xs, ys = c._line_item.getData()
    ix, iy = c._isect_item.getData()
    note(f"[{tag}] 2D line vertices={0 if xs is None else len(xs)} "
         f"markers={0 if ix is None else len(ix)} labels={len(c._labels)} "
         f"info={w.load_line_info.text()!r}")
    if xs is not None and len(xs) > 1:
        import numpy as np
        dx = np.diff(np.asarray(xs))
        note(f"[{tag}] line Ua {float(np.min(xs)):.1f}..{float(np.max(xs)):.1f} "
             f"Ia {float(np.min(ys)):.2f}..{float(np.max(ys)):.2f}; "
             f"monotonic Ua: {bool((dx >= 0).all() or (dx <= 0).all())}")
        pts = list(zip([round(float(a), 1) for a in xs], [round(float(b), 2) for b in ys]))
        dump_json((OUT / f"{tag}_2d_line.json"), {
            "line": pts,
            "markers": list(zip([round(float(a), 1) for a in (ix if ix is not None else [])],
                                [round(float(b), 2) for b in (iy if iy is not None else [])])),
            "labels": [lbl.textItem.toPlainText() for lbl in c._labels],
        })


def results_view(w, tag: str) -> None:
    p = w.amp_control_panel
    shot(p.results_label, f"{tag}_results_full")
    scroll = p.results_label.parentWidget().parentWidget()
    shot(scroll, f"{tag}_results_viewport")


def tooltip_shot(text: str, name: str) -> None:
    """What QToolTip would show: plain text is not wrapped unless it is
    wider than the screen (QTipLabel::updateSize)."""
    lbl = QLabel()
    lbl.setFont(QToolTip.font())
    lbl.setPalette(QToolTip.palette())
    lbl.setAutoFillBackground(True)
    lbl.setMargin(1 + app.style().pixelMetric(app.style().PixelMetric.PM_ToolTipLabelFrameWidth))
    lbl.setFrameStyle(QLabel.Shape.StyledPanel)
    lbl.setText(text)
    from PySide6 import QtGui
    rich = QtGui.Qt.mightBeRichText(text)
    lbl.setWordWrap(rich)
    sh = lbl.sizeHint()
    wrapped = rich
    if not rich and sh.width() > SCREEN_W:
        lbl.setWordWrap(True)
        wrapped = True
        sh = lbl.sizeHint()
    lbl.resize(sh)
    if ARGS.platform == "native":
        lbl.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    lbl.show()
    pump(0.05)
    path = OUT / f"tip_{name}.png"
    lbl.grab().save(str(path))
    note(f"tooltip {name}: {sh.width()}x{sh.height()} px wrapped={wrapped} "
         f"chars={len(text)} longest_line={max(len(s) for s in text.splitlines()) if text else 0}")
    lbl.close()


# ── scenarios ──────────────────────────────────────────────────────────

AB = dict(circuit=CIRCUIT_PP, ub=300.0, raa=8.0, pp_ra_dc=0.1, bias=-11.0, swing=9.0)
XFMR = dict(circuit=CIRCUIT_SE_XFMR, ub=300.0, ra=5.2, ra_dc=0.07, bias=-8.0, swing=5.0)
SE = dict(circuit=CIRCUIT_SE, ub=300.0, ra=3.0, bias=-8.0, swing=4.0)
CF = dict(circuit=CIRCUIT_CF, ub=300.0, rk=1.0, rl=10.0, bias=-8.0, swing=4.0)


def run_stage(w, tag, stage, **extra):
    kw = dict(stage)
    circuit = kw.pop("circuit")
    kw.update(extra)
    set_stage(w, circuit, **kw)
    res, text, err = analyse(w, tag)
    describe_result(res, tag)
    return res, text, err


def scenario_AB(w):
    model, pts = quick_pentode("EL84")
    load_series(w, pts, model=model, label="EL84 model")
    select_lamp(w, "EL84")
    select_ug2(w, 250.0)
    w.left_tabs.setCurrentIndex(1)
    w.load_line_cb.setChecked(True)
    for tag, stage in (("A_pp_ab", AB), ("A_se_xfmr", XFMR), ("A_se", SE)):
        run_stage(w, tag, stage, resistor=22.0, bypass=True)
        results_view(w, tag)
        amp_plots(w, tag)
    # the negative space: no capacitor, no resistor
    run_stage(w, "B_pp_ab_nocap", AB, resistor=22.0, bypass=False)
    results_view(w, "B_pp_ab_nocap")
    amp_plots(w, "B_pp_ab_nocap")
    run_stage(w, "B_pp_ab_noresistor", AB, resistor=0.0, bypass=False)
    amp_plots(w, "B_pp_ab_noresistor")
    # the AB stage again with the full window, for H
    run_stage(w, "H_pp_ab", AB, resistor=22.0, bypass=True)
    w.plot_tabs.setCurrentIndex(w.plot_tabs.indexOf(w.amplifier_tab))
    pump(0.3)
    shot(w, "H_window_top")
    p = w.amp_control_panel
    outer = p.parentWidget().parentWidget()   # the QScrollArea of the column
    outer.ensureWidgetVisible(p.results_label.parentWidget().parentWidget())
    pump(0.3)
    shot(w, "H_window_results_scrolled")
    note(f"panel sizeHint={p.sizeHint().width()}x{p.sizeHint().height()} "
         f"column={outer.viewport().width()}x{outer.viewport().height()} "
         f"results label={p.results_label.width()}x{p.results_label.height()} "
         f"results viewport={p.results_label.parentWidget().width()}x"
         f"{p.results_label.parentWidget().height()}")


def scenario_C(w):
    pts = json.loads(EL84_REAL.read_text(encoding="utf-8"))["points"]
    load_series(w, pts, model=None, label="EL84 ER_L1 (real)")
    select_lamp(w, "EL84")
    select_ug2(w, 250.0)
    show_only_ug2(w, 250.0)
    w.left_tabs.setCurrentIndex(1)
    w.load_line_cb.setChecked(True)
    run_stage(w, "C_pp_nomodel", AB)
    plot2d(w, "C_pp_nomodel")
    run_stage(w, "C_pp_nomodel_a", AB, bias=-7.0, swing=4.0)
    plot2d(w, "C_pp_nomodel_classA")
    # all Ug2 families displayed, as after loading
    w.ug2_display_combo.set_all_checked(True)
    pump(0.5)
    plot2d(w, "C_pp_nomodel_allug2")
    model, mpts = quick_pentode("EL84")
    load_series(w, mpts, model=model, label="EL84 model")
    select_ug2(w, 250.0)
    run_stage(w, "C_pp_model", AB)
    plot2d(w, "C_pp_model")


def scenario_C2(w):
    """Bias between two measured levels: where do the Q cross, the drawn
    path and the 'Iq per tube' of the results each put the rest point?"""
    import numpy as np
    pts = json.loads(EL84_REAL.read_text(encoding="utf-8"))["points"]
    load_series(w, pts, model=None, label="EL84 ER_L1 (real)")
    select_lamp(w, "EL84")
    select_ug2(w, 250.0)
    show_only_ug2(w, 250.0)
    w.left_tabs.setCurrentIndex(1)
    w.load_line_cb.setChecked(True)
    for bias, swing in ((-7.5, 3.0), (-8.5, 2.5)):
        tag = f"C2_pp_nomodel_{abs(bias):g}"
        res, text, err = run_stage(w, tag, AB, bias=bias, swing=swing)
        plot2d(w, tag)
        c = w.working_line
        qx, qy = c._q_item.getData()
        xs, ys = c._line_item.getData()
        iq = [ln for ln in text.splitlines() if "Iq" in ln]
        if qx is not None and len(qx) and xs is not None and len(xs) > 1:
            order = np.argsort(xs)
            on_line = float(np.interp(qx[0], np.asarray(xs)[order], np.asarray(ys)[order]))
            note(f"[{tag}] Q cross ({qx[0]:.1f}, {qy[0]:.2f}); drawn path at that Ua: "
                 f"{on_line:.2f} mA; results: {iq}")
        geo = (res.working_line.swing_geometry or {}) if res else {}
        note(f"[{tag}] swing geometry rest=({geo.get('ua_0')}, {geo.get('ia_0')})")


def scenario_D(w):
    p = w.amp_control_panel
    seq = [CIRCUIT_SE, CIRCUIT_CF, CIRCUIT_PP, CIRCUIT_CF, CIRCUIT_SE_XFMR,
           CIRCUIT_CF, CIRCUIT_SE]
    rows = []
    for c in seq:
        p.circuit_combo.setCurrentIndex(p.circuit_combo.findData(c))
        pump(0.2)
        rows.append((c, p.opt_ra_btn.isEnabled(), p.opt_ra_btn.toolTip()))
        note(f"[D] circuit={c} opt_ra enabled={p.opt_ra_btn.isEnabled()} "
             f"tip={p.opt_ra_btn.toolTip()[:60]!r}")
        if c == CIRCUIT_CF:
            shot(p.opt_ra_btn.parentWidget(), "D_cf_buttons")
    dump_json((OUT / "D_opt_ra.json"), rows)
    p.circuit_combo.setCurrentIndex(p.circuit_combo.findData(CIRCUIT_PP))
    pump(0.2)
    shot(p.opt_ra_btn.parentWidget(), "D_pp_buttons")
    # what the button does where it is enabled
    model, pts = quick_pentode("EL84")
    load_series(w, pts, model=model, label="EL84 model")
    select_lamp(w, "EL84")
    select_ug2(w, 250.0)
    for tag, stage in ((CIRCUIT_PP, AB), (CIRCUIT_SE, SE), (CIRCUIT_SE_XFMR, XFMR)):
        run_stage(w, f"D_optra_{tag}_before", stage)
        before = (p.ra_spin.value(), p.pp_raa_spin.value())
        res_before = p.results_label.text()
        p.opt_ra_btn.click()
        pump(1.5)
        after = (p.ra_spin.value(), p.pp_raa_spin.value())
        changed = p.results_label.text() != res_before
        note(f"[D] Optimize Ra in {tag}: (ra, pp_raa) {before} -> {after}; "
             f"results changed: {changed}")
        w.plot_tabs.setCurrentIndex(w.plot_tabs.indexOf(w.amplifier_tab))
        pump(0.3)
        shot(w.amplifier_tab, f"D_optra_{tag}_after_plots")


def scenario_E(w):
    p = w.amp_control_panel
    keys = [("amp.swing_tip", p.swing_spin), ("amp.screen_bypass_tip", p.screen_bypass_cb),
            ("amp.screen_resistor_tip", p.screen_resistor_spin),
            ("amp.screen_supply_tip", p.screen_supply_spin)]
    for key, widget in keys:
        live = widget.toolTip()
        ok = live == t(key)
        note(f"[E] {key}: widget tooltip == t(key): {ok}")
        tooltip_shot(live, key.replace(".", "_"))
    p.circuit_combo.setCurrentIndex(p.circuit_combo.findData(CIRCUIT_CF))
    pump(0.1)
    tooltip_shot(p.opt_ra_btn.toolTip(), "amp_opt_ra_tip_follower")
    p.circuit_combo.setCurrentIndex(p.circuit_combo.findData(CIRCUIT_PP))
    pump(0.1)
    # the screen row in the panel, as the user sees it
    p.screen_resistor_spin.setValue(22.0)
    p.screen_bypass_cb.setChecked(True)
    pump(0.3)
    shot(p._screen_widget, "E_screen_row")
    shot(p.circuit_combo.parentWidget(), "E_circuit_section")


def scenario_F(w):
    from app.export_manager import SpiceExportDialog
    dlg = SpiceExportDialog(w, series_labels={0: "EL84 model", 1: "EL84 real"},
                            loaded_models={0: MODEL_TYPE_KOREN})
    if ARGS.platform == "native":
        dlg.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    dlg.show()
    pump(0.3)
    shot(dlg, "F_export_dialog_default")
    dlg.cb_amp_schematic.setChecked(True)
    dlg.amp_circuit_combo.setCurrentIndex(dlg.amp_circuit_combo.findData(CIRCUIT_PP))
    pump(0.3)
    dlg.adjustSize()
    pump(0.2)
    shot(dlg, "F_export_dialog_pp")
    for name, widget, key in (("asc", dlg.cb_amp_schematic, "tip.Spice_amp_asc"),
                              ("circuit", dlg.amp_circuit_combo, "tip.Spice_amp_circuit"),
                              ("rload", dlg.rload_combo, "tip.Spice_rload")):
        tip = widget.toolTip()
        note(f"[F] {name}: tooltip set={bool(tip)} == t({key}): {tip == t(key)} "
             f"visible={widget.isVisible()}")
        tooltip_shot(tip, f"F_{name}")
    note(f"[F] rload label text={dlg._rload_label.text()!r} flow label="
         f"{dlg._flow_label.text()!r} tubeB label={dlg._pp_label_b.text()!r}")
    dlg.reject()


def scenario_G(w):
    real = json.loads(EL84_REAL.read_text(encoding="utf-8"))["points"]
    model, mpts = quick_pentode("EL84")
    stages = ((CIRCUIT_SE, SE), (CIRCUIT_SE_XFMR, XFMR), (CIRCUIT_CF, CF), (CIRCUIT_PP, AB))
    for data_tag, pts, mdl in (("real", real, None), ("model", mpts, model)):
        load_series(w, pts, model=mdl, label=f"EL84 {data_tag}")
        select_lamp(w, "EL84")
        select_ug2(w, 250.0)
        if data_tag == "real":
            show_only_ug2(w, 250.0)
        w.left_tabs.setCurrentIndex(1)
        w.load_line_cb.setChecked(True)
        for st_tag, stage in stages:
            tag = f"G_{data_tag}_{st_tag}"
            res, text, err = run_stage(w, tag, stage)
            results_view(w, tag)
            amp_plots(w, tag)
            plot2d(w, tag)
            tab = w.amplifier_tab
            thd_items = [i for i in tab.thd_pout_plot.listDataItems()
                         if i.getData()[0] is not None and len(i.getData()[0])]
            ra_items = [i for i in tab.hd_ra_plot.listDataItems()
                        if i.getData()[0] is not None and len(i.getData()[0])]
            note(f"[{tag}] thd plot curves={len(thd_items)} ra plot curves={len(ra_items)} "
                 f"results chars={len(text)} exc={'yes' if err else 'no'}")
            warn_lines = [ln for ln in text.splitlines() if "\u26a0" in ln]
            for ln in warn_lines:
                note(f"[{tag}] WARN LINE: {ln.strip()[:300]}")


def scenario_I(w):
    """The 'insufficient signal' text in the results, as a user meets it."""
    model, pts = quick_pentode("EL84")
    load_series(w, pts, model=model, label="EL84 model")
    select_lamp(w, "EL84")
    select_ug2(w, 250.0)
    w.left_tabs.setCurrentIndex(1)
    bias = float(os.environ.get("UI_BIAS", "-14.5"))
    swing = float(os.environ.get("UI_SWING", "0.2"))
    circuit = os.environ.get("UI_CIRCUIT", CIRCUIT_SE)
    stage = dict(SE) if circuit == CIRCUIT_SE else dict(XFMR)
    res, text, err = run_stage(w, "I_insufficient", stage, bias=bias, swing=swing)
    results_view(w, "I_insufficient")
    note(f"[I] insufficient text present: {t('amp.insufficient_signal')[:20] in w.amp_control_panel.results_label.text()}")


SCENARIOS = {"I": scenario_I, "AB": scenario_AB, "C": scenario_C, "C2": scenario_C2, "D": scenario_D,
             "E": scenario_E, "F": scenario_F, "G": scenario_G}


def main() -> int:
    only = [s for s in ARGS.only.split(",") if s] or list(SCENARIOS)
    w = build_window()
    try:
        for name in only:
            print(f"[{name}]", flush=True)
            try:
                SCENARIOS[name](w)
            except Exception:  # noqa: BLE001
                note(f"SCENARIO {name} CRASHED:\n{traceback.format_exc()}")
    finally:
        (OUT / "log.txt").write_text("\n".join(LOG), encoding="utf-8")
        w.close()
        pump(0.2)
    leaked = [p for p in STORE.rglob("*") if p.is_file()]
    print(f"files in redirected store: {len(leaked)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
