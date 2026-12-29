"""Amplifier control panel, optimizer and Pareto selection, looked at in
the real main window (native, never shown).

    py tools/low_priority.py py -X utf8 tools/ui_check/panel_check.py --locale en --only panel,tips

Pictures and dumps go to tmp/ui_check/panel/<locale>/.
Both measurement stores are redirected BEFORE the window is built.
"""
from __future__ import annotations

import argparse
import html as html_mod
import json
import re
import sys
import time
import traceback
from pathlib import Path

APP = Path(__file__).resolve().parents[2]
# pictures, dumps and the redirected stores: generated output
HERE = APP / "tmp" / "ui_check" / "panel"
HERE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP / "tools"))
from lm19.amplifier.constants import (
    CLASS_A_POWER_PERCENT,
    OPT_TARGET_BALANCED,
    OPT_TARGET_MAX_POUT,
    OPT_TARGET_MIN_THD,
    TAP_SWEEP_OFF,
    TAP_SWEEP_PRESETS,
    TAP_SWEEP_PRESETS_CUSTOM,
    CLASS_A_POWER_OFF,
)
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE

WINDOW_W, WINDOW_H = 1536, 793
CONV = APP / "tests" / "spice_test_data" / "converted"
EL84_REAL = CONV / "pentode_EL84_ER_L1_real.json"
T300B_REAL = CONV / "triode_300B_curvetracedata.json"


def dump_json(path: Path, data: object) -> None:
    """Write a record of a run. It may hold numpy numbers and paths: it
    is made plain first, then written by the project's one JSON writer."""
    write_json(path, json.loads(json.dumps(data, default=str)))


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--locale", default="en")
    ap.add_argument("--only", default="")
    return ap.parse_args()


ARGS = parse_args()
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

OUT = HERE / ARGS.locale
OUT.mkdir(parents=True, exist_ok=True)
STORE = HERE / "store"
STORE.mkdir(parents=True, exist_ok=True)

import i18n_setup  # noqa: E402
from lm19.io_utils import write_json  # noqa: E402

i18n_setup.setup(ARGS.locale)

from PySide6.QtCore import QPointF, Qt  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QAbstractButton, QAbstractSpinBox, QApplication, QComboBox, QDialog,
    QGroupBox, QLabel, QWidget,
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

# Top-N dialog: driven without exec(), grabbed, a row picked
from app.optimizer_top_n_dialog import OptimizerTopNDialog  # noqa: E402

_generic_exec = QDialog.exec
TOPN = {"row": 0, "tag": "topn", "rows": None, "headers": None}


def _exec_patch(self):
    if isinstance(self, OptimizerTopNDialog):
        self.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        self.show()
        pump(0.3)
        tab = self.table
        headers = [tab.horizontalHeaderItem(c).text() for c in range(tab.columnCount())]
        hidden = [tab.isColumnHidden(c) for c in range(tab.columnCount())]
        rows = []
        for r in range(tab.rowCount()):
            rows.append([tab.item(r, c).text() if tab.item(r, c) else ""
                         for c in range(tab.columnCount())])
        TOPN["headers"] = [h for h, hd in zip(headers, hidden) if not hd]
        TOPN["rows"] = [[v for v, hd in zip(row, hidden) if not hd] for row in rows]
        self.grab().save(str(OUT / f"{TOPN['tag']}_topn_dialog.png"))
        note(f"[{TOPN['tag']}] Top-N dialog {self.width()}x{self.height()} "
             f"rows={tab.rowCount()} headers={TOPN['headers']}")
        row = min(TOPN["row"], tab.rowCount() - 1)
        tab.selectRow(row)
        self._accept_selection()
        res = self.result()
        self.hide()
        return int(res)
    return _generic_exec(self)


QDialog.exec = _exec_patch
QDialog.exec_ = _exec_patch

from app.main_window import MainWindow  # noqa: E402
from lm19.amplifier.constants import (  # noqa: E402
    CIRCUIT_CF, CIRCUIT_PP, CIRCUIT_SE, CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT, HD_METHOD_AUTO, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT,
)
from lm19.tube_sim import quick_pentode, quick_triode  # noqa: E402

CIRCUITS = (CIRCUIT_SE, CIRCUIT_SE_XFMR, CIRCUIT_CF, CIRCUIT_PP)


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
    w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    w.resize(WINDOW_W, WINDOW_H)
    w.show()
    pump(0.5)
    note(f"window {w.width()}x{w.height()} style={app.style().name()} "
         f"platform={app.platformName()}")
    return w


def select_lamp(w, name: str) -> None:
    idx = w.lamp_combo.findText(name)
    if idx >= 0:
        w.lamp_combo.setCurrentIndex(idx)
    pump(0.1)
    note(f"lamp {name}: idx={idx} is_triode={getattr(w, '_is_triode', None)}")


def load_series(w, points, model=None, label="EL84", extra=None) -> None:
    """extra: list of (points, model, label) further series."""
    pm = w.plot_mgr
    pm.clear_all()
    from app.ui_theme import SERIES_PALETTE
    allp = [dict(p, series_id=0) for p in points]
    labels = {0: label}
    colors = {0: SERIES_PALETTE[0]}
    track = {0: False}
    models = {0: model} if model is not None else {}
    for i, (pts, mdl, lbl) in enumerate(extra or [], start=1):
        allp += [dict(p, series_id=i) for p in pts]
        labels[i] = lbl
        colors[i] = SERIES_PALETTE[i % len(SERIES_PALETTE)]
        track[i] = False
        if mdl is not None:
            models[i] = mdl
    pm.points = allp
    pm.series_labels = labels
    pm.series_colors = colors
    pm.series_ug2_track = track
    pm.series_models = models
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
    note(f"ug2_calc_combo -> {combo.currentText()!r} "
         f"(items {[combo.itemText(i) for i in range(combo.count())]})")


def show_only_ug2(w, value: float) -> None:
    combo = w.ug2_display_combo
    vals = combo.all_values()
    pick = min(vals, key=lambda v: abs(v - value)) if vals else None
    if pick is not None:
        combo.set_checked_values([pick])
        combo.selectionChanged.emit()
    pump(0.4)


def set_stage(w, circuit, *, ub=300.0, ra=None, bias=-8.0, swing=0.0,
              ra_dc=None, raa=None, pp_ra_dc=None, rk=None, rl=None,
              resistor=0.0, supply=0.0, bypass=False, hd=None, tap=0.0,
              cathode=0.0, pa_max=None, sources=None):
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
        p.windings.ul_tap_spin.setValue(tap)
        p.windings.cathode_form_combo.setCurrentIndex(0)
        p.windings.cathode_winding_spin.setValue(cathode)
        if pa_max is not None:
            p.pa_max_spin.setValue(pa_max)
        if hd is not None:
            p.hd_method_combo.setCurrentIndex(p.hd_method_combo.findData(hd))
        if sources is not None:
            dc = p.data_source_combo
            dc.set_checked_keys(sources) if hasattr(dc, "set_checked_keys") else None
    finally:
        p._block_signals = False
    p._update_circuit_widgets()
    p._update_screen_feed_widgets()
    p.windings.tell_the_other_forms()


def analyse(w, tag: str):
    started = time.perf_counter()
    err = None
    try:
        w.amplifier.update()
    except Exception:  # noqa: BLE001
        err = traceback.format_exc()
        note(f"EXCEPTION in analysis {tag}:\n{err}")
    pump(1.0)
    dt = time.perf_counter() - started
    res = w.amplifier.result
    text = html_to_text(w.amp_control_panel.results_label.text())
    (OUT / f"{tag}_results.txt").write_text(text, encoding="utf-8")
    note(f"[{tag}] analysed in {dt:.1f}s; error={getattr(res, 'error', None)}")
    return res, text, err


def numbers_of(res):
    """{source: (thd, pout_mw, method)} + pp."""
    out = {}
    if res is None:
        return out
    if res.pp_dist:
        out["pp"] = (res.pp_dist.get("thd"), res.pp_dist.get("pout_mw"),
                     res.pp_dist.get("method_used", res.pp_dist.get("method")))
    for name, sr in (res.per_source or {}).items():
        if sr.dist:
            out[name] = (sr.dist.get("thd"), sr.dist.get("pout_mw"),
                         sr.method_used)
        else:
            out[name] = (None, None, f"err={sr.dist_error}")
    return out


# ═══════════════════════════ A: panel states ═══════════════════════════

NAMED_TYPES = (QAbstractButton, QComboBox, QAbstractSpinBox, QLabel, QGroupBox)


def panel_attr_names(p):
    names = {}
    for k, v in vars(p).items():
        if isinstance(v, QWidget):
            names[id(v)] = k
    for tap, cb in p.sweeps.ul_preset_cbs.items():
        names[id(cb)] = f"ul_preset_cbs[{tap}]"
    return names


def visibility_table(p):
    rows = {}
    for k, v in sorted(vars(p).items()):
        if isinstance(v, QWidget) and not k.startswith("__"):
            rows[k] = (v.isVisibleTo(p), v.isEnabled())
    for tap, cb in p.sweeps.ul_preset_cbs.items():
        rows[f"ul_preset_cbs[{tap}]"] = (cb.isVisibleTo(p), cb.isEnabled())
    return rows


def expand_all(p):
    for gb in p.findChildren(QGroupBox):
        if gb.isCheckable() and not gb.isChecked():
            gb.setChecked(True)
    pump(0.1)


def scenario_panel(w):
    p = w.amp_control_panel
    w.left_tabs.setCurrentIndex(1)
    expand_all(p)
    tables = {}
    for kind, (mdl, pts), lamp, ug2 in (
            (TOPOLOGY_PENTODE, quick_pentode("EL84"), "EL84", 250.0),
            (TOPOLOGY_TRIODE, quick_triode("12AU7"), "ECC82", None)):
        load_series(w, pts, model=mdl, label=f"{lamp} model")
        select_lamp(w, lamp)
        if ug2:
            select_ug2(w, ug2)
        for c in CIRCUITS:
            stage = dict(ub=300.0, ra=5.0, bias=-8.0 if kind == TOPOLOGY_PENTODE else -8.0,
                         swing=0.0)
            if c == CIRCUIT_PP:
                stage.update(raa=8.0)
            set_stage(w, c, **stage)
            p.circuit_combo.setCurrentIndex(p.circuit_combo.findData(c))
            pump(0.2)
            analyse(w, f"A_{kind}_{c}")
            tables[f"{kind}_{c}"] = visibility_table(p)
            shot(p, f"A_{kind}_{c}_panel")
            if c == CIRCUIT_PP:
                # every PP row shown: sweeps on, mismatched pair
                p.sweeps.ul_sweep_mode_combo.setCurrentIndex(
                    p.sweeps.ul_sweep_mode_combo.findData(TAP_SWEEP_PRESETS_CUSTOM))
                p.sweeps.cathode_sweep_mode_combo.setCurrentIndex(1)
                p.pp_matched_check.setChecked(False)
                p.screen_resistor_spin.setValue(22.0)
                p.windings.cathode_winding_spin.setValue(10.0)
                p.optimizer.opt_target_combo.setCurrentIndex(2)
                p.optimizer.opt_class_a_mode_combo.setCurrentIndex(2)
                pump(0.6)
                tables[f"{kind}_{c}_allrows"] = visibility_table(p)
                shot(p, f"A_{kind}_{c}_allrows_panel")
                # back to defaults
                p.sweeps.ul_sweep_mode_combo.setCurrentIndex(0)
                p.sweeps.cathode_sweep_mode_combo.setCurrentIndex(0)
                p.pp_matched_check.setChecked(True)
                p.screen_resistor_spin.setValue(0.0)
                p.windings.cathode_winding_spin.setValue(0.0)
                p.optimizer.opt_target_combo.setCurrentIndex(0)
                p.optimizer.opt_class_a_mode_combo.setCurrentIndex(0)
                pump(0.6)
            if c == CIRCUIT_SE_XFMR:
                p.windings.cathode_winding_spin.setValue(10.0)
                p.windings.ul_tap_spin.setValue(43.0)
                p.screen_resistor_spin.setValue(1.0)
                pump(0.6)
                shot(p.windings.parentWidget(), f"A_{kind}_se_xfmr_windings_circuit")
                for form in range(p.windings.cathode_form_combo.count()):
                    p.windings.cathode_form_combo.setCurrentIndex(form)
                    pump(0.4)
                    note(f"[A_{kind}] cathode form {p.windings.cathode_form_combo.currentText()!r}: "
                         f"spin={p.windings.cathode_winding_spin.text()!r} load={p.ra_spin.text()!r} "
                         f"info={p.windings.windings_info_label.text()!r}")
                p.windings.cathode_form_combo.setCurrentIndex(0)
                p.windings.cathode_winding_spin.setValue(0.0)
                p.windings.ul_tap_spin.setValue(0.0)
                p.screen_resistor_spin.setValue(0.0)
                pump(0.6)
    # the whole window at the amplifier panel, PP pentode
    dump_json((OUT / "A_visibility.json"), tables)
    # differences between circuits/kinds in a compact text table
    keys = sorted({k for tb in tables.values() for k in tb})
    lines = ["widget | " + " | ".join(tables)]
    for k in keys:
        cells = []
        for tb in tables.values():
            v, e = tb.get(k, (None, None))
            cells.append(("V" if v else "-") + ("" if e else "d"))
        if len(set(cells)) > 1 or k.startswith(("screen", "ul_", "cathode", "opt_ug2", "opt_ub", "opt_class")):
            lines.append(f"{k} | " + " | ".join(cells))
    (OUT / "A_visibility.txt").write_text("\n".join(lines), encoding="utf-8")
    # window shots: top and scrolled to optimizer / results
    mdl, pts = quick_pentode("EL84")
    load_series(w, pts, model=mdl, label="EL84 model")
    select_lamp(w, "EL84")
    select_ug2(w, 250.0)
    set_stage(w, CIRCUIT_PP, ub=300.0, raa=8.0, bias=-11.0, swing=9.0)
    analyse(w, "A_window_pp")
    w.plot_tabs.setCurrentIndex(w.plot_tabs.indexOf(w.amplifier_tab))
    pump(0.3)
    shot(w, "A_window_top")
    outer = p.parentWidget().parentWidget()
    outer.ensureWidgetVisible(p.optimizer.opt_status_label)
    pump(0.2)
    shot(w, "A_window_optimizer")
    outer.ensureWidgetVisible(p.verify_status_label)
    pump(0.2)
    shot(w, "A_window_results")
    note(f"panel sizeHint={p.sizeHint().width()}x{p.sizeHint().height()} "
         f"column viewport={outer.viewport().width()}x{outer.viewport().height()}")
    # texts of every label for raw keys / placeholders
    texts = []
    for lbl in p.findChildren(QLabel):
        texts.append(("QLabel", lbl.text()))
    for gb in p.findChildren(QGroupBox):
        texts.append(("QGroupBox", gb.title()))
    for b in p.findChildren(QAbstractButton):
        texts.append((type(b).__name__, b.text()))
    for c in p.findChildren(QComboBox):
        for i in range(c.count()):
            texts.append(("combo-item", c.itemText(i)))
    for s in p.findChildren(QAbstractSpinBox):
        texts.append(("spin", s.text() + " | special=" + getattr(s, "specialValueText", lambda: "")()))
    bad = [x for x in texts if re.search(r"%\{|\bamp\.[a-z_]+|\breport\.[A-Za-z_]+", x[1] or "")]
    (OUT / "A_texts.txt").write_text("\n".join(f"{a}: {b}" for a, b in texts), encoding="utf-8")
    note(f"[A] texts={len(texts)} suspicious(raw key/placeholder)={bad}")


# ═══════════════════════════ B: tooltips ═══════════════════════════

def scenario_tips(w):
    p = w.amp_control_panel
    expand_all(p)
    names = panel_attr_names(p)
    lines = []
    missing = []
    for widget in p.findChildren(QWidget):
        if not isinstance(widget, (QAbstractButton, QComboBox, QAbstractSpinBox, QGroupBox)):
            continue
        if isinstance(widget, QGroupBox) and not widget.isCheckable():
            continue
        # skip internal children of composite widgets (spin line edits etc.)
        name = names.get(id(widget), f"<{type(widget).__name__} '{getattr(widget, 'text', lambda: '')() if hasattr(widget, 'text') else ''}'>")
        if isinstance(widget, QGroupBox):
            name = f"group '{widget.title()}'"
        tip = widget.toolTip()
        if not tip:
            missing.append(name)
        lines.append(f"### {name} [{type(widget).__name__}]\n{tip}\n")
        if isinstance(widget, QComboBox):
            for i in range(widget.count()):
                it = widget.itemData(i, Qt.ItemDataRole.ToolTipRole)
                if it:
                    lines.append(f"    item {widget.itemText(i)!r}: {it}\n")
    # circuit-dependent tooltip (follower)
    p.circuit_combo.setCurrentIndex(p.circuit_combo.findData(CIRCUIT_CF))
    pump(0.1)
    lines.append(f"### opt_ra_btn (cf)\n{p.opt_ra_btn.toolTip()}\n")
    p.circuit_combo.setCurrentIndex(p.circuit_combo.findData(CIRCUIT_SE))
    pump(0.1)
    # left tab, plot tab tips
    lines.append(f"### Pareto plot title/axes: {w.amplifier_tab.pareto_plot.getPlotItem().titleLabel.text} | "
                 f"{w.amplifier_tab.pareto_plot.getPlotItem().getAxis('left').labelText} | "
                 f"{w.amplifier_tab.pareto_plot.getPlotItem().getAxis('bottom').labelText}\n")
    (OUT / "B_tooltips.txt").write_text("\n".join(lines), encoding="utf-8")
    note(f"[B] interactive widgets={len(lines)} missing tooltips={missing}")


# ═══════════════════════════ C: optimizer ═══════════════════════════

def read_panel(w):
    p = w.amp_control_panel
    return dict(
        circuit=p.circuit_combo.currentData(),
        ub=p.ub_spin.value(), ra=p.ra_spin.value(), raa=p.pp_raa_spin.value(),
        ug1=p.ug1_spin.value(), swing=p.swing_spin.value(),
        ug2=w.ug2_calc_combo.currentText(),
        tap=p.windings.ul_tap_spin.value(), cathode=p.windings.cathode_winding_spin.value(),
        cf_rk=p.cf_rk_spin.value(), cf_rl=p.cf_rl_spin.value(),
        pa_max=p.pa_max_spin.value(), hd=p.hd_method_combo.currentData(),
        cathode_form=p.windings.cathode_form_combo.currentText(),
    )


def pt_dict(pt):
    if pt is None:
        return None
    return dict(ub=round(pt.ub, 2), ug2=round(pt.ug2, 2), ug1=round(pt.ug1, 3),
                ra=round(pt.ra, 3), swing=round(pt.half_swing, 3),
                thd=round(pt.thd, 4), pout_mw=round(pt.pout_mw, 2),
                pa_w=round(pt.pa_mw / 1000, 3), cls=pt.amp_class,
                method=pt.hd_method, tap=pt.ul_tap, cfb=pt.cathode_winding,
                valid=pt.valid, max_swing=round(pt.max_swing, 2),
                p_classA_w=round(pt.p_classA_w, 3))


def configure_optimizer(w, *, target=OPT_TARGET_MIN_THD, thd_max=0.0, pout_min=0.0,
                        balanced_w=None, class_a=(CLASS_A_POWER_OFF, 0.0), ul_mode=TAP_SWEEP_OFF,
                        cathode_sweep=None, ub_range=(200.0, 350.0),
                        ug2_range=(150.0, 300.0)):
    p = w.amp_control_panel
    p.optimizer.setChecked(True)
    p.optimizer.opt_target_combo.setCurrentIndex(p.optimizer.opt_target_combo.findData(target))
    if balanced_w is not None:
        p.optimizer.opt_balanced_weight_spin.setValue(balanced_w)
    p.optimizer.opt_thd_max_spin.setValue(thd_max)
    p.optimizer.opt_pout_min_spin.setValue(pout_min)
    p.optimizer.opt_class_a_mode_combo.setCurrentIndex(p.optimizer.opt_class_a_mode_combo.findData(class_a[0]))
    p.optimizer.opt_class_a_value_spin.setValue(class_a[1])
    p.sweeps.ul_sweep_mode_combo.setCurrentIndex(p.sweeps.ul_sweep_mode_combo.findData(ul_mode))
    if cathode_sweep:
        p.sweeps.cathode_sweep_mode_combo.setCurrentIndex(1)
        p.sweeps.cathode_sweep_min_spin.setValue(cathode_sweep[0])
        p.sweeps.cathode_sweep_max_spin.setValue(cathode_sweep[1])
        p.sweeps.cathode_sweep_steps_spin.setValue(cathode_sweep[2])
    else:
        p.sweeps.cathode_sweep_mode_combo.setCurrentIndex(0)
    p.optimizer.opt_ub_min_spin.setValue(ub_range[0])
    p.optimizer.opt_ub_max_spin.setValue(ub_range[1])
    p.optimizer.opt_ug2_min_spin.setValue(ug2_range[0])
    p.optimizer.opt_ug2_max_spin.setValue(ug2_range[1])
    pump(0.3)


def run_optimizer(w, tag, *, timeout=600.0, cancel_after=None):
    p = w.amp_control_panel
    w.amplifier.optimizer.result = None
    w.warning_indicator.tell("optimizer", [])
    started = time.perf_counter()
    p.optimizer.opt_run_btn.click()
    seen = []
    cancelled_at = None
    running_btns = (p.optimizer.opt_run_btn.isVisibleTo(p), p.optimizer.opt_cancel_btn.isVisibleTo(p),
                    p.optimizer.opt_apply_btn.isEnabled())
    while w.amplifier.optimizer.worker is not None:
        app.processEvents()
        el = time.perf_counter() - started
        cur = (p.optimizer.opt_progress.value(), p.optimizer.opt_progress.format())
        if not seen or seen[-1][1:] != cur:
            seen.append((round(el, 1),) + cur)
        if cancel_after is not None and cancelled_at is None and el > cancel_after:
            p.optimizer.opt_cancel_btn.click()
            cancelled_at = el
            shot(p.optimizer, f"{tag}_cancel_clicked_optgroup")
        if el > timeout:
            note(f"[{tag}] TIMEOUT after {el:.0f}s — cancelling")
            p.optimizer.opt_cancel_btn.click()
            cancelled_at = el
            timeout = 1e9
        time.sleep(0.02)
    pump(0.3)
    dt = time.perf_counter() - started
    res = w.amplifier.optimizer.result
    status = p.optimizer.opt_status_label.text()
    rec = dict(tag=tag, seconds=round(dt, 1), cancelled_at=cancelled_at,
               running_btns=running_btns,
               idle_btns=(p.optimizer.opt_run_btn.isVisibleTo(p), p.optimizer.opt_cancel_btn.isVisibleTo(p),
                          p.optimizer.opt_progress.isVisibleTo(p), p.optimizer.opt_apply_btn.isEnabled(),
                          p.optimizer.opt_top_n_btn.isEnabled()),
               progress=[s for s in seen if s[2]][:40],
               status=status, ui_warnings=dict(w.warning_indicator.told))
    if res is not None:
        rec.update(
            n_grid=len(res.grid_points), n_valid=sum(1 for q in res.grid_points if q.valid),
            n_pareto=len(res.pareto_front), n_refined=len(res.refined_pareto or []),
            best=pt_dict(res.best), refined=pt_dict(res.refined),
            warning=res.warning, warnings=list(res.warnings),
            methods=sorted({q.hd_method for q in res.grid_points}),
            refined_methods=sorted({q.hd_method for q in (res.refined_pareto or [])}),
            ug2_values=sorted({round(q.ug2, 1) for q in res.grid_points})[:12],
            ub_values=sorted({round(q.ub, 1) for q in res.grid_points})[:12],
            taps=sorted({q.ul_tap for q in res.grid_points}),
            cfbs=sorted({round(q.cathode_winding, 4) for q in res.grid_points}),
            max_pa_valid=max((q.pa_mw for q in res.grid_points if q.valid), default=0) / 1000,
            refined_pareto=[pt_dict(q) for q in (res.refined_pareto or [])],
        )
    note(f"[{tag}] optimizer {dt:.1f}s status={status!r}")
    dump_json((OUT / f"{tag}_opt.json"), rec)
    tab = w.amplifier_tab
    w.plot_tabs.setCurrentIndex(w.plot_tabs.indexOf(tab))
    pump(0.3)
    shot(tab, f"{tag}_pareto")
    shot(p.optimizer, f"{tag}_optgroup")
    return res, rec


def compare(w, tag, how, pt, res_before=None):
    panel = read_panel(w)
    res = w.amplifier.result
    nums = numbers_of(res)
    lines = [f"[{tag}/{how}] point {pt_dict(pt)}", f"   panel {panel}"]
    if res is not None and res.params is not None:
        rp = res.params
        lines.append(f"   analysed params: ub={rp.ub} ra={rp.ra} pp_raa={rp.pp_raa} ug1={rp.ug1_bias} "
                     f"hs={rp.half_swing} ug2_filter={getattr(rp, 'ug2_filter', None)} "
                     f"cfb={rp.cathode_winding} tap={rp.ul_tap} cf_rl={rp.cf_rl} hd={rp.hd_method}")
    devs = {}
    for name, (thd, pout, method) in nums.items():
        if thd is None:
            lines.append(f"   {name}: no numbers ({method})")
            continue
        d_thd = (thd - pt.thd) / pt.thd * 100 if pt.thd else float("nan")
        d_pout = (pout - pt.pout_mw) / pt.pout_mw * 100 if pt.pout_mw else float("nan")
        devs[name] = (round(d_thd, 1), round(d_pout, 1))
        lines.append(f"   {name}: THD {thd:.3f}% (pt {pt.thd:.3f}%, {d_thd:+.1f}%)  "
                     f"Pout {pout:.1f} mW (pt {pt.pout_mw:.1f}, {d_pout:+.1f}%)  method={method} "
                     f"(pt {pt.hd_method})")
    lines.append(f"   status tail: {w.amp_control_panel.optimizer.opt_status_label.text().splitlines()[-1:]}")
    for ln in lines:
        note(ln)
    with open(OUT / "C_apply.txt", "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return devs


def apply_best(w, tag, res):
    p = w.amp_control_panel
    pt = res.refined or res.best
    p.optimizer.opt_apply_btn.click()
    pump(1.5)
    return compare(w, tag, "apply_best", pt)


class _FakeClick:
    def __init__(self, pos):
        self._pos = pos

    def button(self):
        return Qt.MouseButton.LeftButton

    def scenePos(self):
        return self._pos


def pareto_click(w, tag, res):
    tab = w.amplifier_tab
    data = list(tab.pareto_plot.points)
    if not data:
        note(f"[{tag}] no Pareto data to click")
        return None
    # the point with the most power (usually not the best one)
    target = max(data, key=lambda q: q.pout_mw)
    if res.refined is not None and target is res.refined and len(data) > 1:
        target = sorted(data, key=lambda q: q.pout_mw)[-2]
    w.plot_tabs.setCurrentIndex(w.plot_tabs.indexOf(tab))
    tab.show_pareto()
    pump(0.3)
    vb = tab.pareto_plot.getViewBox()
    scene = vb.mapViewToScene(QPointF(target.pout_mw / 1000.0, target.thd))
    picked = []
    tab.pareto_clicked.connect(picked.append)
    tab.pareto_plot._on_clicked(_FakeClick(scene))
    tab.pareto_clicked.disconnect(picked.append)
    pump(1.5)
    if not picked:
        note(f"[{tag}] Pareto click emitted nothing")
        return None
    same = picked[0] is target
    note(f"[{tag}] Pareto click picked target: {same}")
    shot(tab, f"{tag}_after_pareto_click")
    return compare(w, tag, "pareto_click", picked[0])


def apply_topn(w, tag, res, row=1):
    p = w.amp_control_panel
    TOPN["row"] = row
    TOPN["tag"] = tag
    cands = list(res.refined_pareto) if res.refined_pareto else list(res.pareto_front)
    p.optimizer.opt_top_n_btn.click()
    pump(1.5)
    if TOPN["rows"] is None:
        note(f"[{tag}] Top-N did not open")
        return None
    dump_json((OUT / f"{tag}_topn.json"), {"headers": TOPN["headers"], "rows": TOPN["rows"]})
    pt = cands[min(row, len(cands) - 1)]
    TOPN["rows"] = None
    return compare(w, tag, f"topn_row{row}", pt)


DATA = {}


def data(kind):
    if kind not in DATA:
        if kind == "el84_model":
            DATA[kind] = quick_pentode("EL84")
        elif kind == "el84_real":
            DATA[kind] = (None, json.loads(EL84_REAL.read_text(encoding="utf-8"))["points"])
        elif kind == "12au7_model":
            DATA[kind] = quick_triode("12AU7")
        elif kind == "300b_real":
            DATA[kind] = (None, json.loads(T300B_REAL.read_text(encoding="utf-8"))["points"])
    return DATA[kind]


LAMP = {"el84_model": "EL84", "el84_real": "EL84", "12au7_model": "ECC82", "300b_real": "ECC82"}


def prepare(w, kind, circuit, stage, hd=HD_METHOD_AUTO):
    mdl, pts = data(kind)
    load_series(w, pts, model=mdl, label=kind)
    select_lamp(w, LAMP[kind])
    if "el84" in kind:
        select_ug2(w, 250.0)
        if kind == "el84_real":
            show_only_ug2(w, 250.0)
    w.left_tabs.setCurrentIndex(1)
    set_stage(w, circuit, hd=hd, **stage)
    analyse(w, f"prep_{kind}_{circuit}")


SE_ST = dict(ub=300.0, ra=5.0, bias=-8.0, swing=0.0)
XF_ST = dict(ub=300.0, ra=5.2, ra_dc=0.07, bias=-8.0, swing=0.0)
CF_ST = dict(ub=300.0, rk=1.0, rl=10.0, bias=-8.0, swing=0.0)
PP_ST = dict(ub=300.0, raa=8.0, pp_ra_dc=0.1, bias=-11.0, swing=0.0)
T_SE_ST = dict(ub=300.0, ra=20.0, bias=-8.0, swing=0.0, pa_max=2.75)
T_PP_ST = dict(ub=300.0, raa=20.0, pp_ra_dc=0.2, bias=-10.0, swing=0.0, pa_max=2.75)
B300_SE = dict(ub=400.0, ra=3.0, bias=-80.0, swing=0.0, pa_max=36.0)
B300_PP = dict(ub=400.0, raa=5.0, pp_ra_dc=0.1, bias=-80.0, swing=0.0, pa_max=36.0)

RUNS = {
    # tag: (data, circuit, stage, hd, optimizer kwargs, apply checks)
    "o01_se_model_auto_minthd": ("el84_model", CIRCUIT_SE, SE_ST, HD_METHOD_AUTO, {}, True),
    "o02_se_real_auto_minthd": ("el84_real", CIRCUIT_SE, SE_ST, HD_METHOD_AUTO, {}, True),
    "o03_xfmr_model_auto_maxpout_cap5": ("el84_model", CIRCUIT_SE_XFMR, XF_ST, HD_METHOD_AUTO,
                                         dict(target=OPT_TARGET_MAX_POUT, thd_max=5.0), True),
    "o04_xfmr_real_5point": ("el84_real", CIRCUIT_SE_XFMR, XF_ST, HD_METHOD_5POINT, {}, True),
    "o05_cf_model_balanced": ("el84_model", CIRCUIT_CF, CF_ST, HD_METHOD_AUTO,
                              dict(target=OPT_TARGET_BALANCED, balanced_w=5.0), True),
    "o06_cf_real_cheb": ("el84_real", CIRCUIT_CF, CF_ST, HD_METHOD_CHEBYSHEV, {}, True),
    "o07_pp_model_auto_maxpout_ul": ("el84_model", CIRCUIT_PP, PP_ST, HD_METHOD_AUTO,
                                     dict(target=OPT_TARGET_MAX_POUT, thd_max=5.0, ul_mode=TAP_SWEEP_PRESETS), True),
    "o08_pp_model_dft_cfb_sweep": ("el84_model", CIRCUIT_PP, PP_ST, HD_METHOD_DFT,
                                   dict(cathode_sweep=(0.0, 20.0, 3)), True),
    "o09_pp_real_cheb_minthd": ("el84_real", CIRCUIT_PP, PP_ST, HD_METHOD_CHEBYSHEV, {}, True),
    "o10_pp_real_5point_ul": ("el84_real", CIRCUIT_PP, PP_ST, HD_METHOD_5POINT,
                              dict(ul_mode=TAP_SWEEP_PRESETS, class_a=(CLASS_A_POWER_PERCENT, 50.0)), True),
    "o11_se_model_screenres": ("el84_model", CIRCUIT_SE, dict(SE_ST, resistor=22.0, bypass=True),
                               HD_METHOD_AUTO, {}, True),
    "o12_se_triode_model": ("12au7_model", CIRCUIT_SE, T_SE_ST, HD_METHOD_AUTO, {}, True),
    "o13_pp_300b_real_windings": ("300b_real", CIRCUIT_PP, dict(B300_PP, cathode=10.0, tap=0.0),
                                  HD_METHOD_AUTO, {}, True),
    "o14_se_real_dft_nomodel": ("el84_real", CIRCUIT_SE, SE_ST, HD_METHOD_DFT, {}, False),
    "o15_se_model_pa6": ("el84_model", CIRCUIT_SE, dict(SE_ST, pa_max=6.0), HD_METHOD_AUTO,
                         dict(target=OPT_TARGET_MAX_POUT), True),
    "o16_xfmr_model_5point": ("el84_model", CIRCUIT_SE_XFMR, XF_ST, HD_METHOD_5POINT, {}, True),
    "o17_pp_model_cheb_balanced": ("el84_model", CIRCUIT_PP, PP_ST, HD_METHOD_CHEBYSHEV,
                                   dict(target=OPT_TARGET_BALANCED, balanced_w=5.0), True),
    "o18_se_300b_real": ("300b_real", CIRCUIT_SE, B300_SE, HD_METHOD_AUTO, {}, True),
    "o19_se_model_ug2_fixed": ("el84_model", CIRCUIT_SE, SE_ST, HD_METHOD_AUTO,
                               dict(ug2_range=(250.0, 250.0)), True),
    "o20_se_model_5point_ub_fixed": ("el84_model", CIRCUIT_SE, SE_ST, HD_METHOD_5POINT,
                                     dict(ub_range=(300.0, 300.0), ug2_range=(250.0, 250.0)), True),
}


def do_run(w, tag):
    kind, circuit, stage, hd, okw, checks = RUNS[tag]
    prepare(w, kind, circuit, stage, hd)
    configure_optimizer(w, **okw)
    res, rec = run_optimizer(w, tag)
    if res is None or not checks:
        return
    try:
        apply_best(w, tag, res)
        pareto_click(w, tag, res)
        apply_topn(w, tag, res, row=1)
        # the results panel after the last apply
        shot(w.amp_control_panel.results_label, f"{tag}_results_after_apply")
    except Exception:  # noqa: BLE001
        note(f"[{tag}] apply checks crashed:\n{traceback.format_exc()}")


def scenario_cancel(w):
    tag = "o99_cancel"
    prepare(w, "el84_real", CIRCUIT_PP, PP_ST, HD_METHOD_CHEBYSHEV)
    configure_optimizer(w, ul_mode=TAP_SWEEP_OFF)
    res, rec = run_optimizer(w, tag, cancel_after=2.0)
    note(f"[{tag}] after cancel: {rec['idle_btns']} status={rec['status']!r}")
    # a normal run right after the cancel works
    configure_optimizer(w)
    w.amp_control_panel.hd_method_combo.setCurrentIndex(
        w.amp_control_panel.hd_method_combo.findData(HD_METHOD_5POINT))
    res2, rec2 = run_optimizer(w, tag + "_rerun")
    note(f"[{tag}] rerun ok: {res2 is not None}")


def make_run_scenario(tag):
    return lambda w: do_run(w, tag)


# ═══════════════════════════ E: re-verify ═══════════════════════════

def q_on_line(w, tag):
    import numpy as np
    w.plot_tabs.setCurrentIndex(w.plot_tabs.indexOf(w.plot))
    pump(1.2)
    shot(w.plot_tabs.parentWidget(), f"{tag}_2d")
    c = w.working_line
    qx, qy = c._q_item.getData()
    xs, ys = c._line_item.getData()
    if qx is None or not len(qx) or xs is None or len(xs) < 2:
        note(f"[{tag}] no Q / no line")
        return
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    # distance from the Q cross to the polyline, in mA at the Q's Ua
    best = 1e9
    for i in range(len(xs) - 1):
        x0, x1 = xs[i], xs[i + 1]
        if min(x0, x1) - 1e-9 <= qx[0] <= max(x0, x1) + 1e-9 and x1 != x0:
            y = ys[i] + (ys[i + 1] - ys[i]) * (qx[0] - x0) / (x1 - x0)
            best = min(best, abs(y - qy[0]))
    note(f"[{tag}] Q cross ({qx[0]:.2f} V, {qy[0]:.3f} mA); |Q - line| at that Ua = "
         f"{best:.3f} mA; line Ua {xs.min():.1f}..{xs.max():.1f}; info={w.load_line_info.text()!r}")


def scenario_reverify(w):
    p = w.amp_control_panel
    # 1. Q cross on the line, bias between measured levels
    for kind, circuit, stage, tag in (
            ("el84_real", CIRCUIT_PP, dict(PP_ST, bias=-7.5, swing=3.0), "E1_pp_real_b7.5"),
            ("el84_model", CIRCUIT_PP, dict(PP_ST, bias=-7.5, swing=3.0), "E1_pp_model_b7.5"),
            ("el84_model", CIRCUIT_SE_XFMR, dict(XF_ST, bias=-7.5, swing=3.0), "E1_xfmr_model_b7.5"),
            ("el84_model", CIRCUIT_SE_XFMR, dict(XF_ST, bias=-7.5, swing=3.0, cathode=10.0, tap=20.0),
             "E1_xfmr_model_b7.5_windings")):
        prepare(w, kind, circuit, stage)
        w.load_line_cb.setChecked(True)
        analyse(w, tag)
        q_on_line(w, tag)
    # 2. two sources + bypassed screen resistor: sustained curves pen
    mdl, pts = data("el84_model")
    load_series(w, pts, model=mdl, label="EL84 model")
    select_lamp(w, "EL84")
    select_ug2(w, 250.0)
    set_stage(w, CIRCUIT_PP, ub=300.0, raa=8.0, pp_ra_dc=0.1, bias=-11.0, swing=9.0,
              resistor=22.0, bypass=True)
    for tag, circuit, stage in (("E2_se_two_sources", CIRCUIT_SE, dict(SE_ST, swing=4.0)),
                                ("E2_xfmr_two_sources", CIRCUIT_SE_XFMR, dict(XF_ST, swing=4.0)),
                                ("E2_pp_two_sources", CIRCUIT_PP, dict(PP_ST, swing=9.0)),
                                ("E2_se_auto_swing", CIRCUIT_SE, dict(SE_ST, swing=0.0))):
        set_stage(w, circuit, resistor=22.0, bypass=True, **stage)
        res, text, _ = analyse(w, tag)
        tab = w.amplifier_tab
        w.plot_tabs.setCurrentIndex(w.plot_tabs.indexOf(tab))
        pump(0.3)
        shot(tab, f"{tag}_amp_plots")
        styles = []
        for it in tab.thd_pout_plot.listDataItems():
            pen = it.opts.get("pen")
            try:
                styles.append(("main", it.name(), int(pen.style().value) if pen is not None and not isinstance(pen, (str, tuple)) else str(pen)))
            except Exception:  # noqa: BLE001
                styles.append(("main", it.name(), str(pen)))
        for it in tab.thd_pout_plot.power_view.addedItems:
            pen = it.opts.get("pen") if hasattr(it, "opts") else None
            try:
                styles.append(("vb2", None, int(pen.style().value)))
            except Exception:  # noqa: BLE001
                styles.append(("vb2", None, str(pen)))
        legend = tab.thd_pout_plot.getPlotItem().legend
        names = [lbl.text for _, lbl in legend.items] if legend else []
        note(f"[{tag}] sources={list(res.per_source) if res else None} pen styles={styles}")
        note(f"[{tag}] legend={names}")
        # marks at analysed swing / Ra
        inf = [(type(i).__name__, round(float(i.value()), 2), i.angle) for i in tab.thd_pout_plot.getPlotItem().items
               if type(i).__name__ == "InfiniteLine"]
        inf_ra = [(type(i).__name__, round(float(i.value()), 2), i.angle) for i in tab.hd_ra_plot.getPlotItem().items
                  if type(i).__name__ == "InfiniteLine"]
        note(f"[{tag}] InfiniteLines amp plot={inf} ra plot={inf_ra}")
        qlines = [ln for ln in text.splitlines() if "Q" in ln[:6] or "Ug2" in ln or "screen" in ln.lower()]
        note(f"[{tag}] Q/screen lines: {qlines[:8]}")
        # the phrase the legend of this locale has for it
        sustained = t("amp.legend_thd_settled").split(",")[-1].strip(" ()").lower()
        meth = [ln for ln in text.splitlines() if "method" in ln.lower() or sustained in ln.lower()]
        note(f"[{tag}] method/sustained lines: {meth[:10]}")
        shot(w.amp_control_panel.results_label, f"{tag}_results_full")
    # 3. screen outside measured levels, span without width (bypassed)
    set_stage(w, CIRCUIT_SE_XFMR, resistor=5.0, bypass=True, supply=320.0, **dict(XF_ST, swing=4.0))
    res, text, _ = analyse(w, "E3_outside_bypassed")
    warn = [ln for ln in text.splitlines() if "\u26a0" in ln]
    note(f"[E3_outside_bypassed] warnings: {warn}")
    set_stage(w, CIRCUIT_SE_XFMR, resistor=5.0, bypass=False, supply=320.0, **dict(XF_ST, swing=4.0))
    res, text, _ = analyse(w, "E3_outside_unbypassed")
    warn = [ln for ln in text.splitlines() if "\u26a0" in ln]
    note(f"[E3_outside_unbypassed] warnings: {warn}")
    # 3b. a triode with the pentode-only fields set: is anything said?
    mdl3, pts3 = data("12au7_model")
    load_series(w, pts3, model=mdl3, label="12AU7 model")
    select_lamp(w, "ECC82")
    set_stage(w, CIRCUIT_SE_XFMR, **dict(T_SE_ST, ra=10.0, ra_dc=0.2))
    res0, text0, _ = analyse(w, "E3b_triode_plain")
    set_stage(w, CIRCUIT_SE_XFMR, resistor=22.0, bypass=True, tap=43.0,
              **dict(T_SE_ST, ra=10.0, ra_dc=0.2))
    res1, text1, _ = analyse(w, "E3b_triode_tap_resistor")
    note(f"[E3b] numbers plain={numbers_of(res0)} with tap+resistor={numbers_of(res1)}")
    note(f"[E3b] warn lines: {[ln for ln in text1.splitlines() if chr(0x26a0) in ln]}")
    note(f"[E3b] results identical: {text0 == text1}")
    shot(p, "E3b_triode_tap_resistor_panel")
    mdl, pts = data("el84_model")
    load_series(w, pts, model=mdl, label="EL84 model")
    select_lamp(w, "EL84")
    select_ug2(w, 250.0)
    # 3c. the o08 Pareto outlier on the panel: 50 W from two EL84 at 200 V?
    set_stage(w, CIRCUIT_PP, ub=200.0, raa=47.4, pp_ra_dc=0.1, bias=-7.9, swing=97.2,
              cathode=20.0, hd=HD_METHOD_DFT)
    res5, text5, _ = analyse(w, "E5_pp_cfb_outlier")
    note(f"[E5] numbers={numbers_of(res5)}")
    shot(w.amp_control_panel.results_label, "E5_pp_cfb_outlier_results_full")
    w.load_line_cb.setChecked(True)
    q_on_line(w, "E5_pp_cfb_outlier")
    if res5 is not None and res5.pp_dist:
        keys = ("thd", "pout_mw", "pout_fund_mw", "iq_per_tube", "half_swing", "ua_min", "ua_max",
                "anode_beyond_scan_v", "pa_avg_mw", "pdc_mw", "eta_pct", "amp_class")
        note(f"[E5] pp_dist: " + ", ".join(f"{k}={res5.pp_dist.get(k)!r}" for k in keys))
    set_stage(w, CIRCUIT_PP, hd=HD_METHOD_AUTO, **PP_ST)
    # 3d. the o13 best point of the 300B pair typed in by hand
    m6, p6 = data("300b_real")
    load_series(w, p6, model=None, label="300B real")
    select_lamp(w, "ECC82")
    set_stage(w, CIRCUIT_PP, ub=221.0, raa=0.5, pp_ra_dc=0.1, bias=-23.9, swing=16.4,
              cathode=10.0, pa_max=36.0, hd=HD_METHOD_AUTO)
    res6, text6, _ = analyse(w, "E6_300b_pp_by_hand")
    rp = res6.params if res6 else None
    note(f"[E6] numbers={numbers_of(res6)} params ub={rp.ub if rp else None} raa={rp.pp_raa if rp else None} "
         f"ug1={rp.ug1_bias if rp else None} hs={rp.half_swing if rp else None} "
         f"ug2_filter={getattr(rp, 'ug2_filter', None)} cfb={rp.cathode_winding if rp else None}")
    mdl, pts = data("el84_model")
    load_series(w, pts, model=mdl, label="EL84 model")
    select_lamp(w, "EL84")
    select_ug2(w, 250.0)
    # 4. the "fed from" empty-state text and the capacitor tooltip
    set_stage(w, CIRCUIT_SE, resistor=22.0, bypass=True, supply=0.0, **SE_ST)
    pump(0.3)
    sp = p.screen_supply_spin
    fm = sp.fontMetrics()
    le = sp.lineEdit()
    note(f"[E4] supply spin text={sp.text()!r} width={sp.width()} lineEdit={le.width()} "
         f"text advance={fm.horizontalAdvance(sp.text())}")
    shot(p._screen_widget, "E4_screen_row")
    note(f"[E4] bypass tip: {p.screen_bypass_cb.toolTip()!r}")
    note(f"[E4] resistor tip: {p.screen_resistor_spin.toolTip()!r}")
    note(f"[E4] supply tip: {p.screen_supply_spin.toolTip()!r}")


def scenario_layout(w):
    """Layout only (other locales): panel in the PP-all-rows and xfmr
    windings states, optimizer section after a short run, Top-N."""
    p = w.amp_control_panel
    w.left_tabs.setCurrentIndex(1)
    expand_all(p)
    mdl, pts = data("el84_model")
    load_series(w, pts, model=mdl, label="EL84 model")
    select_lamp(w, "EL84")
    select_ug2(w, 250.0)
    set_stage(w, CIRCUIT_SE_XFMR, **dict(XF_ST, cathode=10.0, tap=43.0, resistor=1.0))
    analyse(w, "L_xfmr")
    shot(p, "L_xfmr_panel")
    set_stage(w, CIRCUIT_PP, **dict(PP_ST, resistor=22.0, bypass=True, supply=0.0))
    p.sweeps.ul_sweep_mode_combo.setCurrentIndex(p.sweeps.ul_sweep_mode_combo.findData(TAP_SWEEP_PRESETS_CUSTOM))
    p.sweeps.cathode_sweep_mode_combo.setCurrentIndex(1)
    p.pp_matched_check.setChecked(False)
    p.optimizer.opt_target_combo.setCurrentIndex(2)
    p.optimizer.opt_class_a_mode_combo.setCurrentIndex(2)
    pump(0.6)
    shot(p, "L_pp_allrows_panel")
    p.sweeps.ul_sweep_mode_combo.setCurrentIndex(0)
    p.sweeps.cathode_sweep_mode_combo.setCurrentIndex(0)
    p.pp_matched_check.setChecked(True)
    p.optimizer.opt_target_combo.setCurrentIndex(1)
    p.optimizer.opt_class_a_mode_combo.setCurrentIndex(0)
    p.screen_resistor_spin.setValue(0.0)
    set_stage(w, CIRCUIT_SE, **dict(SE_ST, resistor=22.0, bypass=True))
    shot(p._screen_widget, "L_screen_row")
    sp = p.screen_supply_spin
    note(f"[L] supply spin text={sp.text()!r} width={sp.width()} "
         f"advance={sp.fontMetrics().horizontalAdvance(sp.text())} lineEdit={sp.lineEdit().width()}")
    set_stage(w, CIRCUIT_SE, **SE_ST)
    configure_optimizer(w, target=OPT_TARGET_MAX_POUT, thd_max=5.0)
    res, rec = run_optimizer(w, "L_opt_se_model")
    if res is not None:
        apply_best(w, "L_opt_se_model", res)
        apply_topn(w, "L_opt_se_model", res, row=1)
    w.plot_tabs.setCurrentIndex(w.plot_tabs.indexOf(w.amplifier_tab))
    pump(0.3)
    shot(w, "L_window_top")
    outer = p.parentWidget().parentWidget()
    outer.ensureWidgetVisible(p.optimizer.opt_status_label)
    pump(0.2)
    shot(w, "L_window_optimizer")
    texts = []
    for lbl in p.findChildren(QLabel):
        texts.append(lbl.text())
    for b in p.findChildren(QAbstractButton):
        texts.append(b.text())
    for gb in p.findChildren(QGroupBox):
        texts.append(gb.title())
    for c in p.findChildren(QComboBox):
        texts += [c.itemText(i) for i in range(c.count())]
    texts.append(p.optimizer.opt_status_label.text())
    bad = [x for x in texts if re.search(r"%\{|\bamp\.[a-z_]+|\breport\.[A-Za-z_]+", x or "")]
    (OUT / "L_texts.txt").write_text("\n".join(texts), encoding="utf-8")
    note(f"[L] suspicious texts: {bad}")


def scenario_e7(w):
    """In-app engine vs a fresh engine on the file points (300B PP)."""
    from lm19.amp_engine import AmplifierEngine
    m6, p6 = data("300b_real")
    load_series(w, p6, model=None, label="300B real")
    select_lamp(w, "ECC82")
    set_stage(w, CIRCUIT_PP, ub=221.0, raa=0.5, pp_ra_dc=0.1, bias=-23.9, swing=16.4,
              cathode=10.0, pa_max=36.0, hd=HD_METHOD_AUTO)
    res, text, _ = analyse(w, "E7_300b_pp")
    eng = w.amp_engine
    ap = eng._all_points
    note(f"[E7] app engine points={len(ap)} file points={len(p6)} is_triode={eng._is_triode} "
         f"models={list(eng._series_models)}")
    keys_diff = set(ap[0]) ^ set(p6[0])
    note(f"[E7] first point app={ap[0]} file={p6[0]} key diff={keys_diff}")
    params = res.params
    fields = {k: getattr(params, k) for k in vars(params)}
    note(f"[E7] app params: {fields}")
    import copy
    fresh = AmplifierEngine()
    fresh.set_data([dict(q, series_id=0) for q in p6], series_labels={0: "r"},
                   is_triode=True, series_models={})
    r2 = fresh.analyze(copy.deepcopy(params))
    note(f"[E7] app engine: {numbers_of(res)}; fresh engine same params: {numbers_of(r2)}")
    r3 = eng.analyze(copy.deepcopy(params))
    note(f"[E7] app engine re-run: {numbers_of(r3)}")
    pp_warn = [ln for ln in text.splitlines() if chr(0x26a0) in ln]
    note(f"[E7] warn lines: {pp_warn}")


def scenario_stale(w):
    """A Pareto plot left from an earlier run: what does a click apply?"""
    p = w.amp_control_panel
    prepare(w, "el84_model", CIRCUIT_SE, SE_ST, HD_METHOD_5POINT)
    configure_optimizer(w, ub_range=(300.0, 300.0), ug2_range=(250.0, 250.0))
    res, rec = run_optimizer(w, "S_first_run")
    # another tube, another circuit
    prepare(w, "el84_real", CIRCUIT_PP, PP_ST, HD_METHOD_AUTO)
    w.plot_tabs.setCurrentIndex(w.plot_tabs.indexOf(w.amplifier_tab))
    pump(0.3)
    note(f"[S] after loading other data: pareto page shown={w.amplifier_tab._left_stack.currentIndex() == 1} "
         f"pareto points kept={len(w.amplifier_tab.pareto_plot.points)} apply enabled={p.optimizer.opt_apply_btn.isEnabled()} "
         f"pareto btn checked={p.optimizer.opt_pareto_btn.isChecked()}")
    shot(w.amplifier_tab, "S_stale_pareto_after_new_data")
    before = read_panel(w)
    pareto_click(w, "S_stale", res)
    note(f"[S] panel before stale click {before}")
    note(f"[S] panel after stale click  {read_panel(w)}")


SCENARIOS = {"panel": scenario_panel, "tips": scenario_tips, "e7": scenario_e7,
             "stale": scenario_stale,
             "cancel": scenario_cancel, "reverify": scenario_reverify,
             "layout": scenario_layout}
for _tag in RUNS:
    SCENARIOS[_tag] = make_run_scenario(_tag)


def main() -> int:
    only = [s for s in ARGS.only.split(",") if s] or ["panel", "tips"]
    if only == ["runs"]:
        only = list(RUNS)
    w = build_window()
    try:
        for name in only:
            print(f"[{name}]", flush=True)
            t0 = time.perf_counter()
            try:
                SCENARIOS[name](w)
            except Exception:  # noqa: BLE001
                note(f"SCENARIO {name} CRASHED:\n{traceback.format_exc()}")
            note(f"scenario {name} took {time.perf_counter() - t0:.1f}s")
    finally:
        with open(OUT / "log.txt", "a", encoding="utf-8") as fh:
            fh.write("\n".join(LOG) + "\n")
        w.close()
        pump(0.2)
    leaked = [q for q in STORE.rglob("*") if q.is_file()]
    print(f"files in redirected store: {len(leaked)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
