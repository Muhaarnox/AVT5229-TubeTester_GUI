"""Export/reports failure visibility.

Pins:
- Koren fitters return ``converged`` → ``ModelFitResult``;
- Koren pentode without Ig2 → ``no_ig2`` warning;
- same condition on the SPICE path → ``SpiceFitResult.warnings``;
- dempwolf triode without grid-region points →
  ``dempwolf_grid_defaults`` warning;
- combined-export homogeneity (mixed modes BLOCK, mixed types
  warn + Yes/No — deliberate hybrid policy);
- .utd matrix holes counted and surfaced via ``stats``;
- what is wrong with a fit survives the dialog's accept(): the model has it.
"""

from __future__ import annotations

from typing import Dict, List

import pytest

from i18n_setup import t

from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.tube_model_base import (
    MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_KOREN,
    MODEL_WARN_DEMPWOLF_GRID_DEFAULTS,
    MODEL_WARN_NO_IG2,
    fit_warnings_of,
)
from lm19.utracer_export import UTD_OUTPUT
from tests._sim_rig import wait_for


def _pentode_points(with_ig2: bool) -> List[Dict]:
    from lm19.tube_sim import quick_pentode
    _, pts = quick_pentode("EL84")
    if with_ig2:
        return pts
    return [{k: v for k, v in p.items() if k != "ig2"} for p in pts]


# ── converged propagation ────────────────────────────────────────────

class TestKorenConvergedPropagation:

    def test_scipy_fitters_return_converged(self):
        import numpy as np
        from lm19.spice_export import _fit_koren_scipy
        from lm19.tube_sim import quick_triode
        _, pts = quick_triode("12AU7")
        ua = np.array([p["ua"] for p in pts])
        ug1 = np.array([p["ug1"] for p in pts])
        ia = np.array([p["ia"] for p in pts]) / 1000.0
        out = _fit_koren_scipy(ua, ug1, ia)
        assert len(out) == 3
        assert isinstance(out[2], bool)

    def test_fit_koren_result_carries_converged(self):
        from lm19.tube_sim import fit_koren, quick_triode
        _, pts = quick_triode("12AU7")
        result = fit_koren(pts, topology=TOPOLOGY_TRIODE)
        assert result.converged is True

    def test_forced_false_propagates(self, monkeypatch):
        """A hardwired ``converged=True`` looks like the fitter's own word on
        clean data: here the fitter says False, and the result must too."""
        import lm19.tube_sim as tube_sim
        from lm19.tube_sim import fit_koren, quick_triode
        orig = tube_sim._fit_koren_scipy
        monkeypatch.setattr(
            tube_sim, "_fit_koren_scipy",
            lambda *a, **k: (*orig(*a, **k)[:2], False))
        _, pts = quick_triode("12AU7")
        result = fit_koren(pts, topology=TOPOLOGY_TRIODE)
        assert result.converged is False


# ── a screen nobody has read the current of ──────────────────────────

class TestKorenWithoutIg2:

    def test_no_ig2_warns(self):
        from lm19.tube_sim import fit_koren
        result = fit_koren(_pentode_points(with_ig2=False),
                           topology=TOPOLOGY_PENTODE)
        assert [w["code"] for w in result.warnings] == [MODEL_WARN_NO_IG2]

    def test_with_ig2_no_warning(self):
        from lm19.tube_sim import fit_koren
        result = fit_koren(_pentode_points(with_ig2=True),
                           topology=TOPOLOGY_PENTODE)
        assert result.warnings == []


# ── SPICE export path warning ────────────────────────────────────────

class TestSpiceExportWithoutIg2:

    def test_export_without_ig2_flags_result(self, tmp_path):
        from lm19.spice_export import fit_and_export_spice
        path = str(tmp_path / "EL84.sub")
        result = fit_and_export_spice(
            path, "EL84", _pentode_points(with_ig2=False),
            topology=TOPOLOGY_PENTODE, model_type=MODEL_TYPE_KOREN)
        assert [w["code"] for w in result.warnings] == [MODEL_WARN_NO_IG2]

    def test_export_with_ig2_clean(self, tmp_path):
        from lm19.spice_export import fit_and_export_spice
        path = str(tmp_path / "EL84.sub")
        result = fit_and_export_spice(
            path, "EL84", _pentode_points(with_ig2=True),
            topology=TOPOLOGY_PENTODE, model_type=MODEL_TYPE_KOREN)
        assert result.warnings == []


# ── dempwolf grid defaults warning ───────────────────────────────────

class TestDempwolfGridDefaults:

    def test_no_grid_region_warns(self):
        from lm19.dempwolf import fit_dempwolf
        from lm19.tube_sim import quick_triode
        _, pts = quick_triode("12AU7")
        # mimic a real LM19 scan: no positive-grid region (Ug1 > -1 V)
        pts = [p for p in pts if p["ug1"] <= -1.0]
        assert len(pts) >= 20
        result = fit_dempwolf(pts, topology=TOPOLOGY_TRIODE)
        codes = {w["code"] for w in result.warnings}
        assert MODEL_WARN_DEMPWOLF_GRID_DEFAULTS in codes


# ── combined homogeneity (hybrid) ────────────────────────────────────

class TestCombinedHomogeneity:

    @pytest.fixture()
    def tab(self, qapp):
        from app.compare_tab import CompareTab
        return CompareTab()

    @staticmethod
    def _entry(lamp_type: str, ug2_mode: str) -> Dict:
        return {"lamp_type": lamp_type,
                "data": {"scan": {"ug2_mode": ug2_mode}},
                "points": [{"ua": 1.0, "ug1": -1.0, "ia": 1.0}]}

    def test_mixed_modes_blocked(self, tab, monkeypatch):
        from PySide6.QtWidgets import QMessageBox
        shown = []
        monkeypatch.setattr(
            QMessageBox, "warning",
            staticmethod(lambda _parent, _title, text: shown.append(text)))
        ok = tab.exports._may_be_merged(
            [self._entry("EL84", TOPOLOGY_PENTODE),
             self._entry("EL84", TOPOLOGY_TRIODE_CONNECTED)], "T")
        # ... each mode in words, not by its code
        assert ok is False and shown == [t("msg.Combined_mixed_modes", modes=", ".join(
            f"{t(key)} (1)" for key in ("plot.Legend_mode_pentode", "plot.Legend_mode_triode_connected")))]

    def test_mixed_types_asks(self, tab, monkeypatch):
        from PySide6.QtWidgets import QMessageBox
        asked = {}

        def fake_question(*a, **k):
            asked["yes"] = True
            return QMessageBox.StandardButton.No

        monkeypatch.setattr(QMessageBox, "question",
                            staticmethod(fake_question))
        ok = tab.exports._may_be_merged(
            [self._entry("EL84", TOPOLOGY_PENTODE),
             self._entry("6P14P", TOPOLOGY_PENTODE)], "T")
        assert ok is False and asked.get("yes")

    def test_mixed_types_go_on_when_the_user_says_yes(self, tab, monkeypatch):
        """The twin of the question: a yes lets the export go on."""
        from PySide6.QtWidgets import QMessageBox
        asked = []
        monkeypatch.setattr(
            QMessageBox, "question",
            staticmethod(lambda *a, **k: asked.append(1)
                         or QMessageBox.StandardButton.Yes))
        ok = tab.exports._may_be_merged(
            [self._entry("EL84", TOPOLOGY_PENTODE),
             self._entry("6P14P", TOPOLOGY_PENTODE)], "T")
        assert ok is True and asked == [1]

    def test_homogeneous_passes_silently(self, tab, monkeypatch):
        from PySide6.QtWidgets import QMessageBox
        monkeypatch.setattr(
            QMessageBox, "warning",
            staticmethod(lambda *a: pytest.fail("no dialog expected")))
        monkeypatch.setattr(
            QMessageBox, "question",
            staticmethod(lambda *a, **k: pytest.fail("no dialog expected")))
        ok = tab.exports._may_be_merged(
            [self._entry("EL84", TOPOLOGY_PENTODE),
             self._entry("EL84", TOPOLOGY_PENTODE)], "T")
        assert ok is True


# ── .utd holes counter ───────────────────────────────────────────────

class TestUtdHoles:

    def test_ragged_grid_counts_holes(self):
        from lm19.utracer_export import format_utd
        # 2×2 grid with one missing corner → 1 hole
        pts = [
            {"ua": 100.0, "ug1": -2.0, "ia": 10.0, "ig2": 0.0},
            {"ua": 200.0, "ug1": -2.0, "ia": 20.0, "ig2": 0.0},
            {"ua": 100.0, "ug1": -4.0, "ia": 5.0, "ig2": 0.0},
        ]
        stats: Dict[str, int] = {}
        format_utd(pts, fmt=UTD_OUTPUT, stats=stats)
        assert stats["utd_matrix_holes"] == 1

    def test_full_grid_no_holes(self):
        from lm19.utracer_export import format_utd
        pts = [
            {"ua": 100.0, "ug1": -2.0, "ia": 10.0, "ig2": 0.0},
            {"ua": 200.0, "ug1": -2.0, "ia": 20.0, "ig2": 0.0},
            {"ua": 100.0, "ug1": -4.0, "ia": 5.0, "ig2": 0.0},
            {"ua": 200.0, "ug1": -4.0, "ia": 12.0, "ig2": 0.0},
        ]
        stats: Dict[str, int] = {}
        format_utd(pts, fmt=UTD_OUTPUT, stats=stats)
        assert stats["utd_matrix_holes"] == 0


# ── verdict survives accept ──────────────────────────────────────────

class TestFitVerdictSurvivesAccept:

    @pytest.mark.parametrize("model_type, not_fitted", [
        (MODEL_TYPE_KOREN, []),
        # (a scan that ends at 0 V says nothing of the grid current)
        (MODEL_TYPE_DEMPWOLF, [MODEL_WARN_DEMPWOLF_GRID_DEFAULTS]),
    ])
    def test_the_model_takes_what_is_wrong_with_it_along(
            self, qapp, monkeypatch, model_type, not_fitted):
        """A clean scan of a triode: what is told of the fit is what it had
        no data for, and nothing else."""
        from app.model_dialog import ModelDialog
        from app.model_words import fit_warning_lines
        from lm19.tube_sim import quick_triode
        _, pts = quick_triode("12AU7")
        dlg = ModelDialog(points=pts, is_triode=True)
        accepted = {}
        monkeypatch.setattr(ModelDialog, "accept",
                            lambda self: accepted.setdefault("yes", True))
        # (which model stands first in the list is the order of the imports)
        chosen = dlg.model_type_combo
        chosen.setCurrentIndex(chosen.findData(model_type))
        dlg.fit_radio.setChecked(True)
        dlg._on_accept()
        wait_for(lambda: dlg._fit_worker is None)
        assert accepted.get("yes")
        ((model, _grid, _label),) = dlg.results_multi()
        warnings = fit_warnings_of(model)
        assert [w["code"] for w in warnings] == not_fitted
        verdict, *told = dlg.fit_info.text().splitlines()
        assert verdict and told == fit_warning_lines(warnings)
