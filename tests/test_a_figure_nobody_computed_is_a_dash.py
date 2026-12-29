"""What was not computed is not shown as a figure, and what was taken off the
plots does not stay in their lists.

A scan at two anode voltages gives a stage its distortion, and nothing to read
the slopes of the tube off: the load plot drew its gain and output impedance as
zeros, and the readout said "Gain=0.0".
"""

from __future__ import annotations

import math
from typing import Dict, List

import pytest

from app.clear_dialog import ClearSeriesDialog
from app.main_window import MainWindow
from i18n_setup import t
from lm19.amplifier.constants import HD_METHOD_5POINT
from lm19.label_formats import NO_VALUE
from lm19.tube_sim import load_model


def _scan(anode: tuple) -> List[Dict]:
    model = load_model("12AU7")
    return [{"ua": float(ua), "ug1": float(level), "series_id": 0,
             "ia": round(model.ia(float(ua), float(level)), 3)}
            for level in range(-14, 1, 2) for ua in anode]


@pytest.fixture
def show(window: MainWindow):
    """``show(points)`` — a preamplifier stage analysed on them, with the
    gain and the output impedance on its load plot."""
    def put(points: List[Dict]) -> MainWindow:
        panel, plots = window.amp_control_panel, window.plot_mgr
        panel.hd_method_combo.setCurrentIndex(
            panel.hd_method_combo.findData(HD_METHOD_5POINT))
        for spin, value in ((panel.ub_spin, 250.0), (panel.ra_spin, 47.0),
                            (panel.ug1_spin, -6.0), (panel.swing_spin, 4.0)):
            spin.setValue(value)
        panel.show_gzp_cb.setChecked(True)
        plots.points = points
        plots.refresh_lamp_combos()
        plots.invalidate_cache()
        plots.render_all()
        return window
    return put


def _gain_curve(window: MainWindow) -> List[float]:
    """The gain as it is drawn; empty without a curve of it."""
    return [float(value) for item in window.amplifier_tab.hd_ra_plot.listDataItems()
            if item.name() == t("amp.legend_gain") for value in item.getData()[1]]


class TestAGainNobodyComputed:

    def test_is_no_zero(self, show) -> None:
        tab = show(_scan((10, 290))).amplifier_tab
        rows = tab.hd_ra_plot.rows
        assert rows and all(row["thd"] > 0 for row in rows)
        assert {row["gain"] for row in rows} == {row["zout"] for row in rows} == {None}
        assert _gain_curve(tab.window()) == []
        said = tab.hd_ra_plot.readout_text(47.0, tab.hd_ra_plot.row_at(47.0))
        assert f"Gain={NO_VALUE}  Zout={NO_VALUE}" in said

    def test_one_that_was_computed_is_shown(self, show) -> None:
        tab = show(_scan(tuple(range(10, 301, 20)))).amplifier_tab
        assert min(_gain_curve(tab.window())) > 1.0
        said = tab.hd_ra_plot.readout_text(47.0, tab.hd_ra_plot.row_at(47.0))
        assert f"Gain={tab.hd_ra_plot.row_at(47.0)['gain']:.1f}" in said

    def test_among_others_it_is_a_gap(self, show) -> None:
        """Two rows of the sweep without it: the curve is broken there, and
        the readout beside them has nothing to read between."""
        window = show(_scan(tuple(range(10, 301, 20))))
        result, tab = window.amplifier.result, window.amplifier_tab
        ((_name, source),) = result.per_source.items()
        for row in source.sweep_ra[3:5]:
            row["gain"] = row["zout"] = None
        tab.render(result)
        drawn = _gain_curve(window)
        assert [i for i, value in enumerate(drawn) if math.isnan(value)] == [3, 4]
        beside = 0.5 * (source.sweep_ra[2]["ra"] + source.sweep_ra[3]["ra"])
        assert f"Gain={NO_VALUE}" in tab.hd_ra_plot.readout_text(
            beside, tab.hd_ra_plot.row_at(beside))


class TestTheClear:

    @pytest.mark.parametrize("press", ["_on_remove_all", "_on_remove_selected"])
    def test_leaves_the_scan_in_no_list(
            self, show, press: str, monkeypatch: pytest.MonkeyPatch) -> None:
        window = show(_scan(tuple(range(10, 301, 20))))
        lists = {"shown": window.lamp_display_combo, "calculated": window.lamp_calc_combo,
                 "analysed": window.amp_control_panel.source_combo}
        assert {name: combo.count() for name, combo in lists.items()} == dict.fromkeys(lists, 1)

        def exec_(dialog: ClearSeriesDialog) -> int:
            for box, _sid in dialog._checks:
                box.setChecked(True)
            getattr(dialog, press)()
            return dialog.result()

        monkeypatch.setattr(ClearSeriesDialog, "exec", exec_)
        window._clear_all_plots()
        assert window.plot_mgr.points == []
        assert {name: combo.count() for name, combo in lists.items()} == dict.fromkeys(lists, 0)
