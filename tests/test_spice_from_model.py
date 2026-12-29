"""export_spice_from_model — .sub export from a loaded model, no refit.

Pins:
- byte equivalence with the fit path (Koren triode/pentode): a model
  rebuilt from fit parameters exports into the same file — .sub
  content is single-source (same generators);
- 'no refit' discriminator: a tweaked model parameter lands in .sub
  as-is and distinguishes the output from a fresh fit;
- honest header: without fit_info there are no Fit quality lines
  (stats are not invented), backend = "loaded model (no refit)";
- Dempwolf/Reefman: a model from the lm19 fitter exports, structure
  parameters reach the text (a dispatcher argument swap is caught);
- verification: req.model -> refit is NOT called, basis "loaded";
- SPICE dialog: the checkbox exists only when the selected source has
  a model, radio buttons grey out, the choice reaches the export path.
"""

import pytest

from app.export_manager import export_spice
from lm19.spice_export import export_spice_from_model, fit_and_export_spice
from lm19.tube_params import KorenParams
from lm19.tube_sim import TubeModel, quick_pentode, quick_triode
from lm19.amplifier.constants import (
    CIRCUIT_SE,
    CIRCUIT_PP,
)
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
)
from lm19.tube_model_base import (
    MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_KOREN,
)
from tests._spice_rig import AModel, SpiceExport


POINTS = [{"ua": 1.0, "ug1": -1.0, "ia": 1.0}]


@pytest.fixture(scope="module")
def triode_points():
    _, pts = quick_triode("12AU7")
    return pts


@pytest.fixture(scope="module")
def pentode_points_no_ig2():
    """Without ig2 the fit path emits no Ig2-RMS header line — the
    byte-equivalence below then needs no line juggling."""
    _, pts = quick_pentode("EL84")
    return [{k: v for k, v in p.items() if k != "ig2"} for p in pts]


def _koren_model(result, topology: str) -> TubeModel:
    p = result.params
    return TubeModel(
        name="T1", topology=topology,
        koren=KorenParams(mu=p["mu"], ex=p["ex"], kg1=p["kg1"],
                          kp=p["kp"], kvb=p["kvb"], kg2=p.get("kg2")))


def _fit_info(result) -> dict:
    return {"rms_error": result.rms_error, "max_error": result.max_error,
            "n_points": result.n_points, "backend": "scipy"}


class TestKorenEquivalence:
    def test_triode_byte_identical(self, triode_points, tmp_path):
        fit_sub = tmp_path / "fit.sub"
        r = fit_and_export_spice(str(fit_sub), "T1", triode_points,
                                 topology=TOPOLOGY_TRIODE)
        model_sub = tmp_path / "model.sub"
        export_spice_from_model(str(model_sub), _koren_model(r, TOPOLOGY_TRIODE),
                                tube_type="T1", fit_info=_fit_info(r))
        assert model_sub.read_bytes() == fit_sub.read_bytes()

    def test_pentode_byte_identical(self, pentode_points_no_ig2, tmp_path):
        fit_sub = tmp_path / "fit.sub"
        r = fit_and_export_spice(str(fit_sub), "T1", pentode_points_no_ig2,
                                 topology=TOPOLOGY_PENTODE)
        model_sub = tmp_path / "model.sub"
        export_spice_from_model(str(model_sub), _koren_model(r, TOPOLOGY_PENTODE),
                                tube_type="T1", fit_info=_fit_info(r))
        assert model_sub.read_bytes() == fit_sub.read_bytes()

    def test_tweaked_model_exports_as_is(self, triode_points, tmp_path):
        """The whole point of the API: NO refit — a hand-tweaked parameter
        must land in the .sub verbatim."""
        r = fit_and_export_spice(str(tmp_path / "fit.sub"), "T1",
                                 triode_points, topology=TOPOLOGY_TRIODE)
        model = _koren_model(r, TOPOLOGY_TRIODE)
        model.koren.mu = 123.4567
        out = tmp_path / "tweaked.sub"
        export_spice_from_model(str(out), model, tube_type="T1")
        text = out.read_text(encoding="utf-8")
        assert "MU=123.4567" in text

    def test_no_fit_info_header_is_honest(self, triode_points, tmp_path):
        r = fit_and_export_spice(str(tmp_path / "fit.sub"), "T1",
                                 triode_points, topology=TOPOLOGY_TRIODE)
        out = tmp_path / "m.sub"
        export_spice_from_model(str(out), _koren_model(r, TOPOLOGY_TRIODE),
                                tube_type="T1")
        text = out.read_text(encoding="utf-8")
        assert "Fit quality" not in text
        assert "Data points used" not in text
        assert "loaded model (no refit)" in text

    def test_pentode_without_kg2_refused(self, tmp_path):
        model = TubeModel(name="X", topology=TOPOLOGY_PENTODE,
                          koren=KorenParams(mu=10, ex=1.4, kg1=500,
                                            kp=100, kvb=300, kg2=None))
        with pytest.raises(RuntimeError, match="kg2"):
            export_spice_from_model(str(tmp_path / "x.sub"), model)
        assert not (tmp_path / "x.sub").exists()

    def test_unknown_model_type_refused(self, tmp_path):
        class Alien:
            model_type = "alien"
            topology = TOPOLOGY_TRIODE
            name = "A"

        with pytest.raises(RuntimeError, match="alien"):
            export_spice_from_model(str(tmp_path / "a.sub"), Alien())


class TestDempwolfReefmanFromModel:
    def test_dempwolf_params_reach_sub(self, tmp_path):
        from lm19.dempwolf import fit_dempwolf
        _, pts = quick_pentode("EL84")
        fr = fit_dempwolf(pts, topology=TOPOLOGY_PENTODE)
        out = tmp_path / "dw.sub"
        export_spice_from_model(str(out), fr.model, tube_type="EL84")
        text = out.read_text(encoding="utf-8")
        assert ".SUBCKT EL84" in text
        # struct actually wired through (argument swap would break this)
        assert f"{fr.model.dempwolf.G:.6e}" in text
        assert f"{fr.model.dempwolf.mu:.4f}" in text

    def test_dempwolf_tweak_is_exported_verbatim(self, tmp_path):
        from lm19.dempwolf import fit_dempwolf
        _, pts = quick_pentode("EL84")
        fr = fit_dempwolf(pts, topology=TOPOLOGY_PENTODE)
        fr.model.dempwolf.mu = 77.7777
        out = tmp_path / "dw2.sub"
        export_spice_from_model(str(out), fr.model, tube_type="EL84")
        assert "77.7777" in out.read_text(encoding="utf-8")


    def test_dempwolf_triode_reports_triode_model_type(self, tmp_path,
                                                       triode_points):
        """Twin of the pentode branch: the exported kind must say triode.

        ``model_type`` drives the overlay label and the caller's branch on
        screen-grid data, so a pentode/triode swap here is invisible in the
        .sub text yet wrong everywhere the result object travels.
        """
        from lm19.dempwolf import fit_dempwolf
        fr = fit_dempwolf(triode_points, topology=TOPOLOGY_TRIODE)
        out = tmp_path / "dw_triode.sub"
        res = export_spice_from_model(str(out), fr.model, tube_type="12AU7")
        assert res.model_type == TOPOLOGY_TRIODE
        assert res.algorithm == MODEL_TYPE_DEMPWOLF

    def test_reefman_variant_and_params_reach_sub(self, tmp_path):
        from lm19.reefman import fit_reefman
        _, pts = quick_pentode("EL84")
        rr = fit_reefman(pts, topology=TOPOLOGY_PENTODE)
        out = tmp_path / "rf.sub"
        export_spice_from_model(str(out), rr.model, tube_type="EL84")
        text = out.read_text(encoding="utf-8")
        assert ".SUBCKT EL84" in text
        assert rr.model.reefman.type in text     # variant label honest
        assert f"{rr.model.reefman.mu:.4f}" in text


class TestVerificationUsesLoadedModel:
    def test_no_refit_and_loaded_basis(self, tmp_path, monkeypatch):
        import lm19.ltspice_verify as lv
        from lm19.ltspice_verify import VerifyRequest, run_verification

        _, pts = quick_triode("12AU7")
        r = fit_and_export_spice(str(tmp_path / "f.sub"), "T1", pts,
                                 topology=TOPOLOGY_TRIODE)
        model = _koren_model(r, TOPOLOGY_TRIODE)
        model.koren.mu = 55.5555

        def _no_refit(*a, **k):
            raise AssertionError("fit_and_export_spice called despite model")

        monkeypatch.setattr("lm19.spice_export.fit_and_export_spice",
                            _no_refit)
        monkeypatch.setattr(lv, "ltspice_available", lambda *a: True)
        req = VerifyRequest(circuit=CIRCUIT_SE, tube_type="T1", topology=TOPOLOGY_TRIODE,
                            points=pts, model=model)
        # stop immediately after the .sub export — offline pin
        vr = run_verification(req, workdir=str(tmp_path / "wd"),
                              stop=lambda: True)
        assert "loaded koren model" in vr.basis
        assert vr.fit_rms_ma is None            # no refit → no fresh RMS
        sub = (tmp_path / "wd" / "verify_model.sub").read_text(
            encoding="utf-8")
        assert "MU=55.5555" in sub              # the tweak, not a refit


class TestSpiceDialogLoadedModel:
    def test_checkbox_disabled_without_model(self, qapp):
        from app.export_manager import SpiceExportDialog
        dlg = SpiceExportDialog(loaded_models={})
        assert not dlg.cb_use_loaded.isEnabled()
        assert not dlg.use_loaded_model

    def test_single_model_reachable_without_source_combo(self, qapp):
        """UX fix: models attach to overlay series (never sid 0) — with
        exactly one model and the source combo hidden the checkbox must
        still be usable."""
        from app.export_manager import SpiceExportDialog
        dlg = SpiceExportDialog(series_labels={},
                                loaded_models={5: MODEL_TYPE_KOREN})
        assert dlg.cb_use_loaded.isEnabled()

    def test_checkbox_follows_selected_source(self, qapp):
        from app.export_manager import SpiceExportDialog
        dlg = SpiceExportDialog(
            series_labels={1: "lamp A", 2: "lamp B"},
            loaded_models={1: MODEL_TYPE_DEMPWOLF})
        dlg.pp_tube_a_combo.setCurrentIndex(0)   # sid 1 — has a model
        assert dlg.cb_use_loaded.isEnabled()
        dlg.cb_use_loaded.setChecked(True)
        assert all(not rb.isEnabled() for rb in dlg._model_radios)
        dlg.pp_tube_a_combo.setCurrentIndex(1)   # sid 2 — no model
        assert not dlg.cb_use_loaded.isEnabled()
        assert not dlg.use_loaded_model          # auto-unchecked
        assert all(rb.isEnabled() for rb in dlg._model_radios)

    @pytest.mark.parametrize("model_sid", [0, 5], ids=[
        "of the source", "the only one and no list of sources to choose from"])
    def test_export_path_uses_loaded_model(self, tmp_path, monkeypatch, model_sid):
        """As it is, with no fit. The subcircuit is called after the file,
        its reference data are those of the tube."""
        model = AModel()
        out = SpiceExport(monkeypatch, tmp_path, loaded=True)
        export_spice(parent=None, points=POINTS, tube_type="T1",
                     series_models={model_sid: model})
        assert out.as_is == [("m.sub", model)] and not out.fits
        assert out.named == [("m.sub", "m", "T1")]

    def test_no_silent_model_swap_with_visible_combo(self, tmp_path, monkeypatch):
        """With a VISIBLE source combo a modelless selection must refit,
        never silently borrow the single model of another series
        (defense-in-depth mirror of the dialog-side guard)."""
        out = SpiceExport(monkeypatch, tmp_path, loaded=True)
        export_spice(parent=None, points=POINTS, tube_type="T1",
                     series_labels={1: "lamp A", 5: "model B"},
                     series_models={5: AModel()})
        assert out.fits == [("m.sub", POINTS, None)] and not out.as_is

    def test_pp_mismatched_exports_both_tubes_as_is(self, tmp_path, monkeypatch):
        """The checkbox covers BOTH tubes of a mismatched pair — an as-is
        tube A with a silently refitted tube B would mismatch the pair."""
        model_a, model_b = AModel(), AModel()
        out = SpiceExport(monkeypatch, tmp_path, file="pair.sub", circuit=CIRCUIT_PP,
                          source=1, tube_a=1, tube_b=5, loaded=True)
        all_points = [
            {"ua": 1.0, "ug1": -1.0, "ia": 1.0, "series_id": 1},
            {"ua": 2.0, "ug1": -1.0, "ia": 2.0, "series_id": 5},
        ]
        export_spice(parent=None, points=all_points[:1], tube_type="T1",
                     all_points=all_points,
                     series_models={1: model_a, 5: model_b})
        assert out.as_is == [("pair.sub", model_a), ("pair_B.sub", model_b)]
        assert not out.fits
