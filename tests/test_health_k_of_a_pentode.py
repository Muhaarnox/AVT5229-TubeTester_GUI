"""The K percentage of a pentode compares the same quantity on both sides.

The K a data sheet gives a pentode is the amplification factor of its
first grid to its screen, µg1g2 — EL84: 19, while S x R of its anode is
11 x 40 = 440. The Health test compared the measured S x R with that 19,
and the K percentage of every pentode stood on the ceiling. Now a pentode
taken with a screen supply of its own compares its measured µg1g2 (S /
Sg2) with the µg1g2 of the reference — the card's K for the data sheet, a
measured reference's own; a triode and a triode connection compare S x R
with K as before. A measured reference made before it carried no µg1g2:
against it a pentode has no K percentage rather than a wrong one.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import pytest

from lm19 import health
from lm19.calibration import CalibrationData
from lm19.constants import (
    IA_HW_SCALE,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
)
from lm19.protocol import decode_ug1
from lm19.health import SCORE_CLAMP_MAX_PCT, run_health_test
from lm19.health_index import Measured, ReferenceValues
from lm19.health_refs import (
    REFERENCE_BAD_VALUES_KEY,
    build_reference_from_measurement,
    resolve_reference,
    usable_reference,
    REFERENCE_SOURCE_DATASHEET,
)
from i18n_setup import available_locales, t
from tests._health_rig import FakeClient, health_config, health_lamp, make_health_tab

pytestmark = pytest.mark.usefixtures("no_waiting")

LOCALES_DIR = Path(__file__).resolve().parents[1] / "locales"

# ── module local constants ──
# measured: S x R of a pentode's anode in the hundreds, µg1g2 near the
# card's 19 — every wrong pairing of the two gives another percentage
K_OF_THE_ANODE = 440.0
MU_G1G2 = 20.3
CARD_K = 19.0
MEASURED_REF_MU = 18.0
TRIODE_K = 18.0
_PCT = 100.0
# the fake tube of the run: its screen acts on the current with this µg1g2
SCREEN_MU = 21.0
_FAKE_ANODE_SLOPE = 0.04      # mA/V: R = 25 kOhm
_FAKE_GRID_SHIFT_V = 10.0
_FAKE_S = 6.0                 # mA/V
_FAKE_SCREEN_AT_V = 250.0     # the screen of the plan
_FAKE_UH_V = 6.3


def _point() -> Dict:
    return {"ua": 250.0, "ug1": -7.3, "ug2": 250.0, "ia": 45.0, "ig2": 5.0,
            "uh": 6.3, "ih": 0.76}


def _refs(k: Optional[float], mu: Optional[float]) -> ReferenceValues:
    return ReferenceValues(ia=48.0, s=11.0, r=40.0, k=k, mu_g1g2=mu)


def _k_pct(topology: str, refs: ReferenceValues, *, tied: bool = False,
           mu: Optional[float] = MU_G1G2,
           k: float = K_OF_THE_ANODE) -> Optional[float]:
    found = Measured(ia_op=45.0, s=10.5, r=41.9, k=k, point_op=_point(), mu_g1g2=mu)
    return health._compute_scores(found, refs, health_lamp(topology), health_config(),
                                  emission_enabled=False, tied=tied).k_pct


class TestTheScores:

    def test_a_pentode_compares_its_mu_g1g2_with_the_reference_one(
            self) -> None:
        assert _k_pct(TOPOLOGY_PENTODE, _refs(None, CARD_K)) == \
            pytest.approx(_PCT * MU_G1G2 / CARD_K)

    def test_a_pentode_against_a_reference_without_mu_g1g2_has_none(
            self) -> None:
        """A reference measured before µg1g2 was kept: S x R against S x R
        would say nothing S % and R % do not."""
        assert _k_pct(TOPOLOGY_PENTODE,
                      _refs(K_OF_THE_ANODE * 0.9, None)) is None

    def test_a_pentode_without_its_mu_g1g2_has_none(self) -> None:
        assert _k_pct(TOPOLOGY_PENTODE, _refs(None, CARD_K), mu=None) is None

    def test_a_triode_compares_s_times_r_with_k(self) -> None:
        assert _k_pct(TOPOLOGY_TRIODE, _refs(CARD_K, MEASURED_REF_MU),
                      k=TRIODE_K) == pytest.approx(_PCT * TRIODE_K / CARD_K)

    def test_a_triode_connection_compares_s_times_r_with_k(self) -> None:
        """The screen tied to the anode: the tube is a triode, its µ is
        S x R — µg1g2 measured or not."""
        assert _k_pct(TOPOLOGY_PENTODE, _refs(CARD_K, MEASURED_REF_MU),
                      tied=True, k=TRIODE_K) == \
            pytest.approx(_PCT * TRIODE_K / CARD_K)

    def test_the_ceiling_still_holds(self) -> None:
        assert _k_pct(TOPOLOGY_PENTODE, _refs(None, 1.0)) == \
            SCORE_CLAMP_MAX_PCT


class TestTheReferences:

    def test_the_card_gives_a_pentode_its_k_as_mu_g1g2(self) -> None:
        lamp = health_lamp(TOPOLOGY_PENTODE)
        values = resolve_reference(REFERENCE_SOURCE_DATASHEET, lamp.tube_type, "L1", None,
                                   lamp, tube_mode=TOPOLOGY_PENTODE)
        assert values["reference"]["mu_g1g2"] == lamp.k
        assert values["reference"]["k"] is None

    def test_the_card_gives_a_triode_its_k_as_k(self) -> None:
        lamp = health_lamp(TOPOLOGY_TRIODE)
        values = resolve_reference(REFERENCE_SOURCE_DATASHEET, lamp.tube_type, "L1", None,
                                   lamp, tube_mode=TOPOLOGY_TRIODE)
        assert values["reference"]["k"] == lamp.k
        assert values["reference"]["mu_g1g2"] is None

    def test_a_reference_made_of_a_measurement_carries_its_mu_g1g2(
            self) -> None:
        made = build_reference_from_measurement(
            {"srk": {"s": 10.5, "r": 41.9, "k": K_OF_THE_ANODE,
                     "mu_g1g2": MU_G1G2}})
        assert made["mu_g1g2"] == MU_G1G2
        assert made["k"] == K_OF_THE_ANODE

    def test_a_mu_g1g2_no_tube_can_have_is_taken_out(self) -> None:
        taken = usable_reference({"reference": {"s": 10.5, "mu_g1g2": -4.0}})
        assert taken["reference"]["mu_g1g2"] is None
        assert taken["reference"]["s"] == 10.5
        assert taken[REFERENCE_BAD_VALUES_KEY] == {"mu_g1g2": -4.0}

    def test_the_refs_of_the_test_carry_the_reference_mu_g1g2(self) -> None:
        lamp = health_lamp(TOPOLOGY_PENTODE)
        refs = health._extract_refs(
            {"reference": {"ia": 40.0, "mu_g1g2": MEASURED_REF_MU}}, lamp)
        assert refs.mu_g1g2 == MEASURED_REF_MU
        assert health._extract_refs({"reference": {"ia": 40.0}},
                                    lamp).mu_g1g2 is None


class _ScreenClient(FakeClient):
    """The fake tube with a screen that acts on the current: µg1g2 is
    ``SCREEN_MU`` — S x R of its anode another figure (6 x 25 = 150)."""

    def get_param(self, name: str, real: bool = False) -> int:
        if name == "Ia":
            ua = float(self.state["Ua"])
            ug1 = decode_ug1(int(self.state["Ug1"]))
            ug2 = float(self.state["Ug2"])
            uh = self.state["Uh"] / 10.0
            ia_ma = max(0.0, ua * _FAKE_ANODE_SLOPE + (
                ug1 + _FAKE_GRID_SHIFT_V
                + (ug2 - _FAKE_SCREEN_AT_V) / SCREEN_MU) * _FAKE_S) * (
                    uh / _FAKE_UH_V)
            return int(round(ia_ma / IA_HW_SCALE))
        return super().get_param(name, real)


class TestTheTest:
    """The test itself hands its µg1g2 to the scores: a pin of the scores
    alone would not show that the run passes it."""

    def _run(self, reference: Dict) -> Dict:
        plan = {
            "op": {"ua": 250.0, "ug1": -7.0, "ug2": 250.0, "uh": 6.3,
                   "ih": 0.0},
            "srk": {"delta_ua": 25, "delta_ug1": 0.84, "delta_ug2": 12.0,
                    "points": 5, "repeats": 1},
            "bias_servo": {"enabled": False},
        }
        return run_health_test(
            client=_ScreenClient(), lamp=health_lamp(TOPOLOGY_PENTODE),
            cfg=health_config(), calibration=CalibrationData(), lamp_id="L1",
            name="k", reference_mode=REFERENCE_SOURCE_DATASHEET, reference=reference,
            emission_enabled=False, warmup_s=1, measurement_plan=plan)

    def test_a_pentode_run_scores_its_mu_g1g2(self) -> None:
        m = self._run({"reference": {"ia": 40.0, "s": 11.0, "r": 40.0,
                                     "mu_g1g2": CARD_K}})
        mu = m["srk"]["mu_g1g2"]
        assert mu == pytest.approx(SCREEN_MU, rel=0.05)
        expected = _PCT * mu / CARD_K
        assert expected < SCORE_CLAMP_MAX_PCT
        assert m["health"]["metrics"]["k_pct"] == pytest.approx(expected)
        # and not the anode's S x R against the same figure: that one
        # stands on the ceiling
        assert _PCT * m["srk"]["k"] / CARD_K > SCORE_CLAMP_MAX_PCT


class TestThePanelSaysWhatKCompares:
    """The result panel puts the K percentage of a pentode next to the
    S/R/K line, whose K is S x R of the anode. Its tooltips say that the
    K percentage of a pentode with a screen supply of its own compares
    µg1g2 — the µg2 of the Sg2 line — as the tooltip of the K column of
    the history does. Read off the locale files: a translator falls back
    to English and would hide a locale without the text."""

    # tooltips of percentages no widget of the panel shows any more
    GONE = ("Health_result_k", "Health_result_r", "Health_result_s")

    @staticmethod
    def _texts(locale: str) -> Dict:
        return json.loads((LOCALES_DIR / f"{locale}.json").read_text(
            encoding="utf-8"))

    @pytest.mark.parametrize("locale", available_locales())
    def test_the_tooltips_name_the_k_of_a_pentode(self, locale: str) -> None:
        texts = self._texts(locale)
        # the name the Sg2 line and the history give the factor
        mu_g2 = texts["health"]["col_Mu_g2"]
        for key in ("Health_result_pct", "Health_result_srk"):
            assert mu_g2 in texts["tip"][key], (locale, key)

    def test_the_panel_shows_them(self) -> None:
        tab = make_health_tab()
        try:
            assert tab.result.pct.toolTip() == t("tip.Health_result_pct")
            assert tab.result.srk.toolTip() == t("tip.Health_result_srk")
        finally:
            tab.close()
