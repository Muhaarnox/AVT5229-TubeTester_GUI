"""Tests for model comparison logic (lm19.model_compare)."""

import dataclasses

import numpy as np
import pytest

from lm19.constants import MODEL_TYPE_DEMPWOLF, TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED
from lm19.model_compare import (
    CompareRow,
    FIT_FAILED,
    FIT_NOT_FOR_THE_TUBE,
    FIT_OK,
    FIT_OUTCOMES,
    FIT_WARNED,
    SPICE_MODELS,
    compare_all_models,
    compute_gm_from_data,
    compute_gm_from_model,
    compute_rms_gm,
    _is_compatible,
)
from lm19 import model_compare
from lm19.constants import TOPOLOGY_PENTODE
from lm19.io_utils import write_json
from lm19.label_formats import NO_VALUE
from lm19.tube_model_base import MODEL_REGISTRY
from lm19.tube_model_base import (
    MODEL_WARN_DEMPWOLF_GRID_DEFAULTS,
    MODEL_WARN_REEFMAN_FEW_UG2,
    MODEL_TYPE_KOREN,
    MODEL_TYPE_REEFMAN,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_triode_points():
    """Generate synthetic triode data from 12AX7 reference model."""
    from lm19.tube_sim import quick_triode
    _, pts = quick_triode("12AX7")
    return pts


def _make_pentode_points():
    """Generate synthetic pentode data from EL84 reference model."""
    from lm19.tube_sim import quick_pentode
    _, pts = quick_pentode("EL84")
    return pts


# ---------------------------------------------------------------------------
# gm from data
# ---------------------------------------------------------------------------

class TestGmFromData:

    def test_linear_slope(self):
        """Known linear Ia(Ug1) should give constant gm."""
        # Ia = 2.0 * Ug1 + 10  (gm = 2.0 mA/V)
        points = []
        for ug1 in [-5.0, -4.0, -3.0, -2.0, -1.0]:
            ia = 2.0 * ug1 + 10.0
            points.append({"ua": 200.0, "ug1": ug1, "ug2": 0.0, "ia": ia})
        gm = compute_gm_from_data(points, own_screen=False)
        # Central points should be exactly 2.0
        assert gm[1] == pytest.approx(2.0)
        assert gm[2] == pytest.approx(2.0)
        assert gm[3] == pytest.approx(2.0)

    def test_single_point_gives_nan(self):
        """Single point in group -> gm = NaN."""
        points = [{"ua": 200.0, "ug1": -5.0, "ug2": 0.0, "ia": 1.0}]
        gm = compute_gm_from_data(points, own_screen=False)
        assert np.isnan(gm[0])

    def test_multiple_ua_groups(self):
        """The slope is read along one anode voltage: the points of another,
        met in between, do not enter it."""
        slope = {100.0: 2.0, 200.0: 3.0}      # mA/V
        cutoff = {100.0: -5.0, 200.0: -10.0}  # V, where the current ends
        points = [{"ua": ua, "ug1": ug1, "ug2": 0.0,
                   "ia": slope[ua] * (ug1 - cutoff[ua])}
                  for ug1 in (-3.0, -2.0, -1.0) for ua in slope]
        gm = compute_gm_from_data(points, own_screen=False)
        assert list(gm) == pytest.approx([slope[p["ua"]] for p in points])

    @pytest.mark.parametrize("own_screen, screens", [(True, (200.0, 250.0)), (False, (None,))])
    def test_one_setting_read_a_volt_low(self, own_screen: bool, screens: tuple) -> None:
        """... on some of the curves, as a tester does, is that setting; a
        screen of its own supply is held, one that goes with the anode is not
        asked."""
        points = [{"ua": ua - (n + k) % 2, "ug1": ug1, "ug2": ua - 20.0 if ug2 is None else ug2,
                   "ia": (ug2 or 200.0) / 50.0 * (ug1 + 12.0)}
                  for ug2 in screens for k, ua in enumerate((100.0, 150.0, 200.0))
                  for n, ug1 in enumerate((-8.0, -6.0, -4.0, -2.0))]
        gm = compute_gm_from_data(points, own_screen)
        assert list(gm) == pytest.approx([p["ug2"] / 50.0 if own_screen else 4.0 for p in points])

    @pytest.mark.parametrize("mode", [TOPOLOGY_PENTODE, TOPOLOGY_TRIODE_CONNECTED])
    def test_the_comparison_reads_it_by_the_way_the_screen_was_driven(
            self, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
        asked = []
        monkeypatch.setattr(model_compare, "compute_gm_from_data",
                            lambda points, own_screen: asked.append(own_screen) or np.full(len(points), np.nan))
        monkeypatch.setattr(model_compare, "MODEL_REGISTRY", {})
        assert compare_all_models(_make_pentode_points(), mode) == []
        assert asked == [mode == TOPOLOGY_PENTODE]


# ---------------------------------------------------------------------------
# gm from model
# ---------------------------------------------------------------------------

class TestGmFromModel:

    def test_model_gm_positive(self):
        """Model gm should be positive (Ia increases with less negative Ug1)."""
        from lm19.tube_sim import quick_triode
        model, _ = quick_triode("12AX7")
        points = [
            {"ua": 200.0, "ug1": -2.0, "ug2": 0.0, "ia": 0.0},
        ]
        gm = compute_gm_from_model(model, points)
        assert gm[0] > 0  # gm should be positive

    def test_gm_shape(self):
        """Should return one gm per point."""
        from lm19.tube_sim import quick_triode
        model, pts = quick_triode("12AX7")
        gm = compute_gm_from_model(model, pts[:5])
        assert gm.shape == (5,)


# ---------------------------------------------------------------------------
# RMS gm
# ---------------------------------------------------------------------------

class TestRmsGm:

    def test_zero_error_on_self(self):
        """Model gm compared to itself should give ~0 RMS."""
        from lm19.tube_sim import quick_triode
        model, pts = quick_triode("12AX7")
        # Use model to generate "data" gm
        data_gm = compute_gm_from_model(model, pts)
        rms = compute_rms_gm(model, pts, data_gm)
        assert rms is not None
        assert rms < 0.01  # near zero

    def test_none_for_few_points(self):
        """Should return None if not enough valid gm points."""
        from lm19.tube_sim import quick_triode
        model, _ = quick_triode("12AX7")
        # All-NaN data_gm
        data_gm = np.full(3, np.nan)
        pts = [{"ua": 200.0, "ug1": -2.0, "ug2": 0.0}] * 3
        rms = compute_rms_gm(model, pts, data_gm)
        assert rms is None


# ---------------------------------------------------------------------------
# Compatibility
# ---------------------------------------------------------------------------

class TestCompatibility:

    def test_koren_all_topologies(self):
        assert _is_compatible(MODEL_TYPE_KOREN, TOPOLOGY_TRIODE)
        assert _is_compatible(MODEL_TYPE_KOREN, TOPOLOGY_PENTODE)
        assert _is_compatible(MODEL_TYPE_KOREN, TOPOLOGY_TRIODE_CONNECTED)

    def test_reefman_pentode_only(self):
        assert _is_compatible(MODEL_TYPE_REEFMAN, TOPOLOGY_PENTODE)
        assert not _is_compatible(MODEL_TYPE_REEFMAN, TOPOLOGY_TRIODE)
        assert not _is_compatible(MODEL_TYPE_REEFMAN, TOPOLOGY_TRIODE_CONNECTED)

    def test_dempwolf_all_topologies(self):
        assert _is_compatible(MODEL_TYPE_DEMPWOLF, TOPOLOGY_TRIODE)
        assert _is_compatible(MODEL_TYPE_DEMPWOLF, TOPOLOGY_PENTODE)


# ---------------------------------------------------------------------------
# SPICE support
# ---------------------------------------------------------------------------

class TestSpiceSupport:

    def test_all_models_supported(self):
        assert MODEL_TYPE_KOREN in SPICE_MODELS
        assert MODEL_TYPE_DEMPWOLF in SPICE_MODELS
        assert MODEL_TYPE_REEFMAN in SPICE_MODELS


# ---------------------------------------------------------------------------
# compare_all_models — triode
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def triode_rows():
    """One comparison, read by every test of a triode."""
    return compare_all_models(_make_triode_points(), TOPOLOGY_TRIODE)


class TestCompareTriode:

    def test_who_can_be_fitted_to_it(self, triode_rows):
        """A row for every model there is, those of a pentode alone too. A
        scan that ends short of 0 V says nothing of the grid current, and the
        model that has one is not simply "OK"."""
        assert len(triode_rows) == len(MODEL_REGISTRY)
        assert {r.model_type: r.status for r in triode_rows} == {
            MODEL_TYPE_KOREN: FIT_OK, MODEL_TYPE_DEMPWOLF: FIT_WARNED,
            MODEL_TYPE_REEFMAN: FIT_NOT_FOR_THE_TUBE}

    def test_ok_is_a_fit_with_nothing_wrong_with_it(self, triode_rows):
        for row in triode_rows:
            assert row.fitted == (row.fit_result is not None)
            if row.fitted:
                assert (row.status == FIT_OK) == (row.fit_result.warnings == [])

    def test_what_is_said_of_a_fit(self, triode_rows):
        """The errors, of a triode without a screen's, and the parameters."""
        fitted = [r for r in triode_rows if r.fitted]
        assert len(fitted) == 2
        for r in fitted:
            assert r.rms_ia is not None and r.rms_ia >= 0
            assert r.rms_ig2 is None
            assert r.rms_gm is not None
            assert r.n_params > 0
        assert all(r.spice_support is True for r in triode_rows)

    def test_the_nearest_first(self, triode_rows):
        """By the error of the anode current; the models a triode has no use
        for are listed, after the others."""
        fitted = [r.rms_ia for r in triode_rows if r.fitted]
        assert len(fitted) >= 2 and fitted == sorted(fitted)
        assert [r.fitted for r in triode_rows] == (
            [True] * len(fitted) + [False] * (len(triode_rows) - len(fitted)))


# ---------------------------------------------------------------------------
# compare_all_models — pentode
# ---------------------------------------------------------------------------

class TestAFitterThatGivesUp:

    def test_its_row_says_so_and_stands_after_the_fitted_ones(self, monkeypatch) -> None:
        # the fitters enter the registry when their modules are imported:
        # this test may be the first of its process to need them
        import lm19.dempwolf  # noqa: F401
        import lm19.reefman  # noqa: F401
        import lm19.tube_sim  # noqa: F401

        def gives_up(_points, _topology):
            raise ValueError("no such tube")

        monkeypatch.setitem(MODEL_REGISTRY, MODEL_TYPE_KOREN, dataclasses.replace(
            MODEL_REGISTRY[MODEL_TYPE_KOREN], fitter=gives_up))
        rows = compare_all_models(_make_triode_points(), TOPOLOGY_TRIODE)
        outcome = {row.model_type: row.status for row in rows}
        assert outcome[MODEL_TYPE_KOREN] == FIT_FAILED
        assert outcome[MODEL_TYPE_REEFMAN] == FIT_NOT_FOR_THE_TUBE
        assert isinstance(next(row.failure for row in rows
                               if row.status == FIT_FAILED), ValueError)
        order = [0 if row.fitted else FIT_OUTCOMES.index(row.status) for row in rows]
        assert 0 in order and order == sorted(order)


class TestComparePentode:

    def test_every_model_is_fitted_to_it(self):
        rows = {r.model_type: r for r in compare_all_models(
            _make_pentode_points(), TOPOLOGY_PENTODE)}
        assert set(rows) == {MODEL_TYPE_KOREN, MODEL_TYPE_DEMPWOLF, MODEL_TYPE_REEFMAN}
        assert all(row.fitted for row in rows.values())
        # one screen level tells little of what the screen does, and a scan
        # that ends at 0 V nothing of the grid current
        assert {kind: [w["code"] for w in row.fit_result.warnings]
                for kind, row in rows.items()} == {
            MODEL_TYPE_KOREN: [],
            MODEL_TYPE_DEMPWOLF: [MODEL_WARN_DEMPWOLF_GRID_DEFAULTS],
            MODEL_TYPE_REEFMAN: [MODEL_WARN_REEFMAN_FEW_UG2]}
        # with the error of the screen current beside that of the anode
        assert all(r.rms_ig2 is not None for r in rows.values())


# ---------------------------------------------------------------------------
# Cancellation
# ---------------------------------------------------------------------------

class TestCancellation:

    def test_cancel_stops_early(self):
        points = _make_triode_points()
        call_count = 0

        def cancel_after_one():
            nonlocal call_count
            call_count += 1
            return call_count > 1

        rows = compare_all_models(points, TOPOLOGY_TRIODE,
                                  cancelled=cancel_after_one)
        # the first model, then the stop: no row of the models after it
        assert len(rows) == 1
        assert rows[0].model_type == next(iter(MODEL_REGISTRY))


# ---------------------------------------------------------------------------
# Progress callback
# ---------------------------------------------------------------------------

class TestProgress:

    def test_progress_called(self):
        points = _make_triode_points()
        calls = []

        def on_progress(current, total, label):
            calls.append((current, total, label))

        compare_all_models(points, TOPOLOGY_TRIODE, on_progress=on_progress)
        # Should call progress for each model + final
        assert len(calls) >= 2
        # Last call should have current == total
        assert calls[-1][0] == calls[-1][1]


class TestNarrowFitterExcept:
    """A refactor regression (AttributeError/TypeError) in a fitter
    must crash visibly — the old broad except showed it as "model didn't
    fit", indistinguishable from honest non-convergence."""

    def _with_broken_fitter(self, exc_type, monkeypatch):
        from lm19 import tube_model_base as tmb
        from lm19.model_compare import compare_all_models
        from lm19.tube_sim import quick_triode
        _, pts = quick_triode("ECC83")
        broken, entry = next(iter(tmb.MODEL_REGISTRY.items()))
        monkeypatch.setattr(
            entry, "fitter",
            lambda points, topology: (_ for _ in ()).throw(exc_type("x")))
        self.broken = broken
        return compare_all_models, pts

    def test_programming_error_propagates(self, monkeypatch):
        import pytest
        compare_all_models, pts = self._with_broken_fitter(
            AttributeError, monkeypatch)
        with pytest.raises(AttributeError):
            compare_all_models(pts, TOPOLOGY_TRIODE)

    def test_data_error_becomes_failed_row(self, monkeypatch):
        compare_all_models, pts = self._with_broken_fitter(
            ValueError, monkeypatch)
        rows = compare_all_models(pts, TOPOLOGY_TRIODE)   # must not raise
        failed = [r for r in rows if r.model_type == self.broken]
        assert len(failed) == 1 and failed[0].status == FIT_FAILED
        assert failed[0].rms_ia is None
        # the others are still compared
        assert len(rows) == len(MODEL_REGISTRY)


def _a_row(label: str, status: str, rms: object) -> CompareRow:
    return CompareRow(model_type=MODEL_TYPE_KOREN, label=label, n_params=5,
                      rms_ia=rms, max_ia=rms, rms_ig2=None, max_ig2=None,
                      rms_gm=rms, spice_support=True, status=status)


class TestOverAFolderOfMeasurements:
    """Every file of ten points and more is compared, in the order of the
    names, on its own points and in its own mode; a file of fewer points is
    left out, and so is one that cannot be read (named in the log)."""

    def test_the_files_and_what_each_is_compared_on(self, tmp_path, monkeypatch):
        pts = _make_triode_points()
        assert len(pts) >= 10
        tubes = tmp_path / "12AX7"
        tubes.mkdir()
        write_json(tubes / "b_triode.json", {"topology": TOPOLOGY_TRIODE, "points": pts})
        write_json(tubes / "a_no_mode.json", {"points": pts[:12]})
        write_json(tubes / "c_short.json", {"topology": TOPOLOGY_TRIODE, "points": pts[:9]})
        write_json(tubes / "e_tied.json", {
            "topology": TOPOLOGY_PENTODE, "scan": {"ug2_mode": TOPOLOGY_TRIODE_CONNECTED},
            "points": [dict(p, ug2=p["ua"]) for p in pts]})
        (tubes / "d_broken.json").write_bytes(b"[1, 2]\n")
        asked = []

        def compare(points, topology):
            asked.append((len(points), topology))
            return [_a_row(MODEL_TYPE_KOREN, FIT_OK, 0.1)]

        monkeypatch.setattr(model_compare, "compare_all_models", compare)
        rows = model_compare.compare_all_files(str(tmp_path))
        assert [(row.file_name, row.n_points, row.topology) for row in rows] == [
            ("a_no_mode.json", 12, TOPOLOGY_PENTODE),
            ("b_triode.json", len(pts), TOPOLOGY_TRIODE),
            ("e_tied.json", len(pts), TOPOLOGY_TRIODE_CONNECTED)]
        assert sorted(asked) == sorted((row.n_points, row.topology) for row in rows)
        assert all(len(row.models) == 1 for row in rows)


class TestThePrintout:

    def test_a_table_for_each_file(self, capsys):
        rows = [model_compare.FileCompareRow(
            file_path="12AX7/a.json", file_name="a.json", n_points=48,
            topology=TOPOLOGY_TRIODE,
            models=[_a_row("Koren", FIT_OK, 0.123),
                    _a_row("Reefman", FIT_NOT_FOR_THE_TUBE, None)])]
        model_compare.print_comparison(rows)
        printed = capsys.readouterr().out
        assert f"a.json  (48 pts, {TOPOLOGY_TRIODE})" in printed
        koren, reefman = [line for line in printed.splitlines()
                          if line.strip().startswith(("Koren", "Reefman"))]
        assert koren.split()[1:] == ["0.123", "0.123", NO_VALUE, "0.123", FIT_OK]
        assert reefman.split()[1:] == [NO_VALUE] * 4 + [FIT_NOT_FOR_THE_TUBE]

    def test_without_results_it_compares_the_store(self, monkeypatch):
        asked = []
        monkeypatch.setattr(model_compare, "compare_all_files",
                            lambda: asked.append(True) or [])
        model_compare.print_comparison()
        assert asked == [True]
