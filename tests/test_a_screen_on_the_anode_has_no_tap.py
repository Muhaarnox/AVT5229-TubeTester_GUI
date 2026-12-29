"""A pentode measured with its screen on the anode is a triode to a stage.

There is no screen left for a tap of the transformer or for a resistor to act
on, and the settings of both were alive: the model fitted to such a series had
no use for them and said so to nobody, and the measured curves pointed to the
figures of the model -- those of the stage without the tap.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import pytest

from app.main_window import MainWindow
from i18n_setup import t
from lm19.amp_engine import WARN_COUPLING_NEEDS_MODEL, AmplifierEngine, AmpParams
from lm19.amplifier.constants import CIRCUIT_CF, CIRCUIT_PP, CIRCUIT_SE_XFMR, HD_METHOD_CHEBYSHEV
from lm19.constants import MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS, TOPOLOGY_TRIODE_CONNECTED
from lm19.tube_model_base import model_as_measured
from lm19.tube_sim import fit_koren, load_model

pytestmark = pytest.mark.smoke_analysis


@pytest.fixture(scope="module")
def tied() -> Tuple[List[Dict], Any]:
    """An EL84 measured with its screen on the anode, and the model fitted to it."""
    tube = load_model("EL84")
    points = [{"ua": float(ua), "ug1": float(ug1), "ug2": float(ua), "ug2_mode": TOPOLOGY_TRIODE_CONNECTED,
               "ia": tube.ia(ua, ug1, ua), "ig2": tube.ig2(ua, ug1, ua)}
              for ug1 in range(-16, 0) for ua in range(20, 301, 10)]
    points = [point for point in points if point["ia"] < 70.0]
    return points, model_as_measured(fit_koren(points, TOPOLOGY_TRIODE_CONNECTED).model, TOPOLOGY_TRIODE_CONNECTED, points)


def _engine(tied: Tuple[List[Dict], Any], with_model: bool = True) -> AmplifierEngine:
    points, model = tied
    engine = AmplifierEngine()
    engine.set_data([dict(p, series_id=0) for p in points], series_labels={}, srk=None, is_triode=False)
    if with_model:
        engine.set_data([dict(p, series_id=0) for p in points], series_labels={}, srk=None, is_triode=False,
                        series_models={1: model}, series_model_parents={1: 0})
    return engine


def _asked(**more: Any) -> AmpParams:
    return AmpParams(**{**dict(
        circuit=CIRCUIT_SE_XFMR, ub=250.0, ra=3.5, ra_dc=0.05, ug1_bias=-8.0, half_swing=4.0, series_id=0,
        hd_method=HD_METHOD_CHEBYSHEV, sources=[SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN], pa_max=12.0, amp_steps=2,
        ra_steps=2), **more})


@pytest.mark.parametrize("part", [{"ul_tap": 0.43}, {"screen_resistor": 1.0}, {"ul_tap": -0.2, "screen_resistor": 2.2}],
                         ids=str)
def test_what_is_asked_of_its_screen_changes_nothing_and_takes_nothing_away(
        tied: Tuple[List[Dict], Any], part: Dict[str, float]) -> None:
    engine = _engine(tied)
    plain, asked = engine.analyze(_asked()), engine.analyze(_asked(**part))
    for source in (SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN):
        figures = asked.per_source[source].dist
        assert figures is not None, source
        assert figures["thd"] == pytest.approx(plain.per_source[source].dist["thd"], rel=1e-9)
        # ... nor is anything said of it: no drop on a resistor nothing flows through
        assert asked.per_source[source].screen_feed is None
        assert asked.per_source[source].warnings == plain.per_source[source].warnings
    # (which the tools around the stage are built on as well)
    assert engine._stage_coupling(_asked(**part)).is_identity


def test_two_tubes_of_a_pair_are_not_told_to_fetch_a_model_for_a_tap(tied: Tuple[List[Dict], Any]) -> None:
    """Windings of two different tubes need one, and there is no tap to need it."""
    engine = AmplifierEngine()
    engine.set_data([dict(p, series_id=sid, ia=share * p["ia"]) for sid, share in ((0, 1.0), (2, 0.9)) for p in tied[0]],
                    series_labels={}, srk=None, is_triode=False)
    figures = engine.analyze(_asked(circuit=CIRCUIT_PP, pp_raa=8.0, pp_matched=False, pp_tube_b_sid=2, ul_tap=0.43,
                                    sources=[SOURCE_MEASUREMENTS]))
    assert figures.pp_dist is not None
    assert WARN_COUPLING_NEEDS_MODEL not in {
        said["code"] for said in figures.per_source[SOURCE_MEASUREMENTS].warnings}


@pytest.mark.parametrize("source", [SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN])
def test_a_follower_has_no_screen_of_its_own_either(tied: Tuple[List[Dict], Any], source: str) -> None:
    """Neither a voltage of it against ground nor a word of the resistor to it."""
    engine = _engine(tied)
    follower = dict(circuit=CIRCUIT_CF, cf_rk=3.0, cf_rl=1.0, sources=[source])
    plain, asked = (engine.analyze(_asked(**follower, **more)).per_source[source]
                    for more in ({}, {"screen_resistor": 1.0}))
    assert "cathode_rest_v" in asked.follower and "screen_v" not in asked.follower
    assert asked.warnings == plain.warnings


def test_a_cathode_winding_acts_on_the_curves_themselves(tied: Tuple[List[Dict], Any]) -> None:
    """The screen was measured moving with the anode, and does so in the stage."""
    engine = _engine(tied, with_model=False)
    measured = [SOURCE_MEASUREMENTS]
    plain = engine.analyze(_asked(sources=measured)).per_source[SOURCE_MEASUREMENTS]
    wound = engine.analyze(_asked(sources=measured, cathode_winding=0.10)).per_source[SOURCE_MEASUREMENTS]
    assert wound.dist is not None and WARN_COUPLING_NEEDS_MODEL not in {said["code"] for said in wound.warnings}
    assert wound.stage["zout"] < 0.75 * plain.stage["zout"]
    assert wound.windings is not None and wound.windings["cathode_winding"] == 0.10


def test_the_settings_of_a_screen_are_off_and_say_why(window: MainWindow, tied: Tuple[List[Dict], Any]) -> None:
    panel = window.amp_control_panel
    panel.windings.ul_tap_spin.setValue(43.0)
    window.plot_mgr.points = [dict(p, series_id=0) for p in tied[0]]
    window.plot_mgr.invalidate_cache()
    window.plot_mgr.render_all()
    assert not panel.windings.ul_tap_spin.isEnabled()
    assert panel.windings.ul_tap_spin.toolTip() == t("amp.screen_tied_tip")
    assert not panel.params_snapshot().ul_tap
