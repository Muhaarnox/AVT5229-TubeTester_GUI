"""The line under the 2D plot says the stage, and what is wrong with it, in the
words and the figures of the panel.

The supply and the load stood in it in English in any language — of a pair
with a cathode winding the load the tube works into under the name of the
winding's; no distortion was "HD unavailable: sparse_data"; a power of
milliwatts read "0.00 W"; and figures the panel calls not to be trusted stood
there with nothing said of them.
"""

from __future__ import annotations

from typing import Callable, Dict, Iterator, List, Optional

import pyqtgraph as pg
import pytest
from PySide6.QtWidgets import QApplication

from app.working_line import WorkingLineController
from i18n_setup import available_locales, locale_override, t
from lm19.amp_engine import AmplifierEngine, AmpParams, WorkingLineView
from lm19.amplifier import figures_not_to_trust
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    DIST_ERR_CODES,
    HD_METHOD_CHEBYSHEV,
    THD_NOT_A_STAGE_PCT,
)
from lm19.constants import MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS
from lm19.label_formats import warned
from lm19.tube_sim import ScanGrid, load_model

SCREEN_V = 250.0
SCAN_SID, MODEL_SID = 0, 1


@pytest.fixture(scope="module")
def engine() -> AmplifierEngine:
    """An EL84, its scan and its model."""
    model = load_model("EL84")
    points = model.generate_scan(ScanGrid(
        ua=(10, 300, 10), ug1=(-16, 0, 1), ug2=(SCREEN_V, SCREEN_V, 50), uh=6.3, ih=0.76))
    made = AmplifierEngine()
    made.set_data([{**p, "series_id": SCAN_SID} for p in points],
                  series_models={MODEL_SID: model}, series_model_parents={MODEL_SID: SCAN_SID})
    return made


def _params(circuit: str, **fields: object) -> AmpParams:
    return AmpParams(**{**dict(
        circuit=circuit, ub=250.0, ug1_bias=-8.0, ra=5.2, ra_dc=0.2, pp_raa=8.0, pp_ra_dc=0.1,
        cf_rk=2.2, cf_rl=10.0, ug2_filter=SCREEN_V, series_id=SCAN_SID, half_swing=4.0,
        sources=[MODEL_TYPE_KOREN]), **fields})


@pytest.fixture
def says(qapp: QApplication) -> Iterator[Callable[[WorkingLineView], List[str]]]:
    """The parts of the line for a view."""
    plot = pg.PlotWidget()
    controller = WorkingLineController(plot, AmplifierEngine(), lambda: AmpParams())
    yield lambda view: controller._info_text(view).split("  │  ")
    plot.close()


# the stage of each circuit as its fields are set, and what the line says of it
STAGES: Dict[str, Dict[str, str]] = {
    CIRCUIT_SE: dict(ra="5.2"),
    CIRCUIT_SE_XFMR: dict(ra="5.20", rdc="200"),
    CIRCUIT_CF: dict(rk="2.2", rl="10"),
    CIRCUIT_PP: dict(raa="8.00", tube="2.00"),
}


class TestTheStage:

    @pytest.mark.parametrize("locale", available_locales())
    @pytest.mark.parametrize("circuit", sorted(STAGES))
    def test_by_the_names_of_its_fields(
            self, engine: AmplifierEngine, says: Callable[[WorkingLineView], List[str]],
            circuit: str, locale: str) -> None:
        view = engine.compute_working_line(_params(circuit))
        with locale_override(locale):
            said = says(view)[0]
            assert said == t(f"plot.Wl_stage_{circuit}", ub="250", **STAGES[circuit])
        # "PP Ub=250V Ra_aa=8.0kΩ (per tube 2.00kΩ)" in any of them
        assert "%{" not in said and "=" not in said
        assert locale == "en" or "per tube" not in said

    def test_the_load_of_a_pair_is_that_of_its_winding(
            self, engine: AmplifierEngine, says: Callable[[WorkingLineView], List[str]],
            ) -> None:
        """With a tenth of the turns in the cathodes the tubes work into 9.7:
        under the name the panel gives to the 8 of the transformer."""
        view = engine.compute_working_line(_params(CIRCUIT_PP, cathode_winding=0.1))
        assert view.load_line.ra_aa == pytest.approx(8.0 * 1.1 ** 2)
        stage, of_the_tube = says(view)[:2]
        assert stage == t("plot.Wl_stage_pp", ub="250", **STAGES[CIRCUIT_PP])
        assert of_the_tube == t("amp.windings_load_line", anode="8.00", tube="9.68")

    def test_so_is_that_of_a_single_tube(
            self, engine: AmplifierEngine, says: Callable[[WorkingLineView], List[str]],
            ) -> None:
        view = engine.compute_working_line(_params(CIRCUIT_SE_XFMR, cathode_winding=0.1))
        assert says(view)[0] == t("plot.Wl_stage_se_xfmr", ub="250", **STAGES[CIRCUIT_SE_XFMR])


class TestTheFigures:

    @staticmethod
    def _view(hd: Optional[Dict] = None, error: Optional[str] = None) -> WorkingLineView:
        return WorkingLineView(circuit=CIRCUIT_SE, hd=hd, hd_error=error,
                               method_used=HD_METHOD_CHEBYSHEV)

    @pytest.mark.parametrize("locale", available_locales())
    def test_without_them_the_reason_is_in_words(
            self, says: Callable[[WorkingLineView], List[str]], locale: str) -> None:
        with locale_override(locale):
            seen = set()
            for code in sorted(DIST_ERR_CODES):
                (said,) = says(self._view(error=code))
                assert code not in said and "%{" not in said and "plot." not in said
                assert t("plot.Wl_method_chebyshev") in said
                seen.add(said)
            assert len(seen) == len(DIST_ERR_CODES), "two reasons in one wording"

    def test_those_not_to_be_trusted_say_so_before_them(
            self, says: Callable[[WorkingLineView], List[str]]) -> None:
        hd = {"thd": THD_NOT_A_STAGE_PCT + 20.0, "hd2": 90.0, "hd3": 80.0, "pout_mw": 4210.0}
        assert figures_not_to_trust(hd)
        said = says(self._view(hd))
        mark = warned(t("plot.Wl_not_to_trust"))
        assert said.index(mark) == next(i for i, part in enumerate(said) if "THD" in part) - 1
        assert mark not in says(self._view({**hd, "thd": 5.0}))

    @pytest.mark.parametrize("milliwatts, written", [(4213.0, "4.21"), (4.37, "0.00437")])
    def test_a_small_power_is_not_none(
            self, says: Callable[[WorkingLineView], List[str]], milliwatts: float,
            written: str) -> None:
        said = says(self._view({"thd": 2.0, "hd2": 2.0, "hd3": 0.2, "pout_mw": milliwatts}))
        assert said[-1] == t("plot.Wl_pout", pout=written)

    def test_of_a_stage_of_the_scan(
            self, engine: AmplifierEngine, says: Callable[[WorkingLineView], List[str]]) -> None:
        """All of it at once: a bias outside the scan."""
        view = engine.compute_working_line(_params(
            CIRCUIT_SE, ug1_bias=-22.0, sources=[SOURCE_MEASUREMENTS]))
        assert view.hd is None and view.hd_error in DIST_ERR_CODES
        assert says(view)[-1] == t(
            "plot.Wl_hd_error", reason=t(f"plot.Wl_no_hd_{view.hd_error}"),
            method=t("plot.Wl_method_chebyshev"))
