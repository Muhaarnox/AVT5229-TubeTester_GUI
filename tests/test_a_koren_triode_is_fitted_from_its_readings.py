"""A Koren triode is fitted from its readings, whatever part of the tube was
scanned.

The fit set out from one set of numbers, its mu taken as the anode voltage
over the span of the grid. Of a scan of three curves a volt apart that made a
mu of a hundred for a tube of four: at every reading the model was cut off,
nothing the search tried changed its error, and it ended where it had begun —
"converged", with an error of 130 % of the current.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

import lm19.tube_sim as tube_sim
from app.model_dialog import ModelDialog
from lm19.constants import MODEL_TYPE_KOREN, TOPOLOGY_PENTODE, TOPOLOGY_TRIODE
from lm19.koren import _koren_ia, _triode_ranges, _triode_starts
from lm19.spice_export import fit_and_export_spice
from lm19.tube_model_base import ModelFitResult, extract_arrays
from lm19.tube_params import KorenParams, list_tubes, lookup_tube
from lm19.tube_sim import fit_koren, load_model, quick_pentode
from tests._sim_rig import wait_for

# (every triode of the reference in a test)
pytestmark = pytest.mark.timeout(60)

TRIODES = sorted(name for name in list_tubes()
                 if lookup_tube(name).topology == TOPOLOGY_TRIODE
                 and lookup_tube(name).koren is not None)
REAL_SCANS = Path(__file__).resolve().parent / "spice_test_data" / "converted"
# What part of the tube is scanned: its grid levels as shares of the bias at
# which 15 % of the current at 0 V is left, and how many of them.
AROUND_THE_BIAS = (1.2, 0.8, 3)
DEEP_BELOW_IT = (1.6, 1.2, 3)
SHORT_OF_ZERO = (2.0, 0.4, 7)
PARTS = {"three curves": AROUND_THE_BIAS, "three deep ones": DEEP_BELOW_IT,
         "short of 0 V": SHORT_OF_ZERO}
READS_WITHIN = 0.004        # the noise of a reading, as a share of it


def _bias(name: str) -> float:
    model = load_model(name)
    full, bias = model.ia(200.0, 0.0), 0.0
    while model.ia(200.0, bias) > 0.15 * full:
        bias -= 0.05
    return bias


def _scan(name: str, part: Tuple[float, float, int]) -> List[Dict]:
    """A scan of the tube of the reference at a few grid levels, as the
    tester reads it."""
    model, bias, noise = load_model(name), _bias(name), np.random.default_rng(3)
    first, last, count = part
    return [{"ua": float(ua), "ug1": round(float(share * bias), 2),
             "ia": round(model.ia(ua, round(float(share * bias), 2))
                         * (1.0 + READS_WITHIN * noise.standard_normal()), 2)}
            for share in np.linspace(first, last, count)
            for ua in range(60, 261, 10)]


def _error_pct(params: List[float], data: object) -> float:
    off = _koren_ia(data.ua, data.ug1, *params) - data.ia
    return float(np.sqrt(np.mean(off ** 2)) / np.mean(data.ia) * 100.0)


class TestAnyPartOfTheTubeIsEnough:

    @pytest.mark.parametrize("part", sorted(PARTS))
    def test_for_every_triode_of_the_reference(self, part: str) -> None:
        assert len(TRIODES) >= 30
        far = {}
        for name in TRIODES:
            fit = fit_koren(_scan(name, PARTS[part]), TOPOLOGY_TRIODE)
            if fit.rms_pct > 5.0 or not fit.converged:
                far[name] = round(fit.rms_pct, 1)
        assert far == {}

    @pytest.mark.parametrize("name", ["300B", "2A3", "845", "6S19P", "ECC82"])
    def test_what_was_not_scanned_comes_out_too(self, name: str) -> None:
        """The curves between 0 V and one and a half of the bias, of which
        three around it were read."""
        model, bias = load_model(name), _bias(name)
        fitted = fit_koren(_scan(name, AROUND_THE_BIAS), TOPOLOGY_TRIODE).model
        true, read = (np.array([m.ia(ua, share * bias) for share in (0.2, 0.5, 1.4)
                                for ua in (100.0, 160.0, 220.0)])
                      for m in (model, fitted))
        assert np.abs(read - true).max() < 0.1 * true.max()


class TestNoScanIsFittedWorse:

    def test_than_from_the_span_of_its_grid(self) -> None:
        """Of the real triodes of the fixtures: the fit is at least as near
        as the one that sets out from that span alone. So it is of a tube of
        high mu far below its bias, whose few readings say less of it than
        the span does."""
        from scipy.optimize import least_squares
        scans = {path.name: json.loads(path.read_text(encoding="utf-8"))["points"]
                 for path in sorted(REAL_SCANS.glob("triode*.json"))[::4]}
        assert len(scans) >= 15
        scans["12AX7, deep"] = _scan("12AX7", DEEP_BELOW_IT)
        compared = 0
        for name, points in scans.items():
            try:
                data = extract_arrays(points, topology=TOPOLOGY_TRIODE)
            except RuntimeError:
                continue        # (too few points for any fit)
            span = max(float(np.ptp(data.ug1)), 1.0)
            mu = min(max(float(np.mean(data.ua)) / span, 2.0), 200.0)
            start = ([mu, 1.3, 200.0, 20.0, 300.0] if mu < 8.0
                     else [mu, 1.4, 1060.0, 600.0, 300.0])
            low, high = _triode_ranges(mu)
            alone = least_squares(
                lambda p: _koren_ia(data.ua, data.ug1, *p) - data.ia,
                np.clip(start, low, high), bounds=(low, high), max_nfev=5000)
            fit = fit_koren(points, TOPOLOGY_TRIODE)
            assert fit.rms_pct <= _error_pct(list(alone.x), data) * 1.0001, name
            compared += 1
        assert compared >= 16


class TestWhereTheFitIsAskedFor:

    def test_in_the_dialog_of_the_window(self, qapp) -> None:
        """The verdict of a tube that is what the reference says it is."""
        dialog = ModelDialog(points=_scan("300B", AROUND_THE_BIAS), is_triode=True)
        dialog.model_type_combo.setCurrentIndex(
            dialog.model_type_combo.findData(MODEL_TYPE_KOREN))
        dialog.fit_radio.setChecked(True)
        dialog._on_accept()
        wait_for(lambda: dialog._fit_worker is None)
        ((model, _grid, _label),) = dialog.results_multi()
        assert model.koren.mu == pytest.approx(lookup_tube("300B").koren.mu, rel=0.15)

    @pytest.mark.parametrize("reference", ["300B", "nobody knows this tube"])
    def test_in_the_spice_file(self, reference: str, tmp_path: Path) -> None:
        """With the set of the reference to set out from as well, and
        without one."""
        result = fit_and_export_spice(
            str(tmp_path / "tube.sub"), "tube", _scan("300B", AROUND_THE_BIAS),
            topology=TOPOLOGY_TRIODE, model_type=MODEL_TYPE_KOREN,
            reference=reference)
        mean = float(np.mean([p["ia"] for p in _scan("300B", AROUND_THE_BIAS)]))
        assert result.rms_error < 0.05 * mean

    def test_the_set_of_the_reference_is_one_of_the_starts(
            self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        points, known = _scan("300B", AROUND_THE_BIAS), lookup_tube("300B").koren
        real, handed = tube_sim.fit_koren, []

        def fit(scan: List[Dict], topology: str,
                ref_koren: Optional[KorenParams] = None) -> ModelFitResult:
            handed.append(ref_koren)
            return real(scan, topology, ref_koren)

        monkeypatch.setattr(tube_sim, "fit_koren", fit)
        fit_and_export_spice(
            str(tmp_path / "tube.sub"), "tube", points, topology=TOPOLOGY_TRIODE,
            model_type=MODEL_TYPE_KOREN, reference="300B")
        assert handed == [known]
        data = extract_arrays(points, topology=TOPOLOGY_TRIODE)
        starts = _triode_starts(data.ua, data.ug1, data.ia, known)
        assert [known.mu, known.ex, known.kg1, known.kp, known.kvb] in starts

    @pytest.mark.parametrize("topology, search", [
        (TOPOLOGY_TRIODE, "_fit_koren_scipy"), (TOPOLOGY_PENTODE, "_fit_pentode_scipy")])
    def test_the_fit_hands_that_set_to_its_search(
            self, topology: str, search: str, monkeypatch: pytest.MonkeyPatch) -> None:
        name = "300B" if topology == TOPOLOGY_TRIODE else "EL84"
        points = (_scan(name, AROUND_THE_BIAS) if topology == TOPOLOGY_TRIODE
                  else quick_pentode(name)[1][::5])
        known, handed = lookup_tube(name).koren, []
        real = getattr(tube_sim, search)
        monkeypatch.setattr(tube_sim, search, lambda *asked, **more: (
            handed.append(asked[-1]), real(*asked, **more))[1])
        fit_koren(points, topology, known)
        assert handed == [known]
