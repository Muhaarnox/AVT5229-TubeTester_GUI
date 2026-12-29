"""The Koren fit to the points of a scan (``lm19.tube_sim.fit_koren``)."""
from __future__ import annotations

from typing import Dict, List, NamedTuple

import pytest

from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.tube_model_base import MODEL_TYPE_KOREN, ModelFitResult, TubeModelProtocol
from lm19.tube_params import lookup_tube
from lm19.tube_sim import TubeModel, fit_koren, quick_pentode, quick_triode


class Fitted(NamedTuple):
    """A tube of the reference, the points made of it without noise, and the
    fit to them."""
    tube: str
    made_of: TubeModel
    points: List[Dict]
    result: ModelFitResult


@pytest.fixture(scope="module")
def triode() -> Fitted:
    made_of, points = quick_triode("12AX7")
    return Fitted("12AX7", made_of, points, fit_koren(points, TOPOLOGY_TRIODE))


@pytest.fixture(scope="module")
def pentode() -> Fitted:
    made_of, points = quick_pentode("EL84")
    return Fitted("EL84", made_of, points, fit_koren(points, TOPOLOGY_PENTODE))


TRIODE_SET = ("mu", "ex", "kg1", "kp", "kvb")
PENTODE_SET = (*TRIODE_SET, "kg2")


class TestPointsOfASetGiveTheSetBack:

    @pytest.mark.parametrize("name", TRIODE_SET)
    def test_of_a_triode(self, triode: Fitted, name: str) -> None:
        made_of = getattr(lookup_tube(triode.tube).koren, name)
        assert triode.result.params[name] == pytest.approx(made_of, rel=0.01)

    @pytest.mark.parametrize("name", PENTODE_SET)
    def test_of_a_pentode(self, pentode: Fitted, name: str) -> None:
        made_of = getattr(lookup_tube(pentode.tube).koren, name)
        assert pentode.result.params[name] == pytest.approx(made_of, rel=0.01)

    def test_its_model_draws_the_currents_of_the_tube(
            self, triode: Fitted, pentode: Fitted) -> None:
        """At a point of the scan and between two of them."""
        for fitted, points in ((triode, ((250.0, -1.5, 0.0), (137.0, -0.8, 0.0))),
                               (pentode, ((250.0, -7.5, 250.0), (93.0, -4.2, 250.0)))):
            for at in points:
                ia = fitted.made_of.ia(*at)
                assert ia > 0.1, (fitted.tube, at)
                assert fitted.result.model.ia(*at) == pytest.approx(ia, rel=0.01)
                assert fitted.result.model.ig2(*at) == pytest.approx(
                    fitted.made_of.ig2(*at), rel=0.01)


class TestWhatAFitSays:

    def test_of_a_triode(self, triode: Fitted) -> None:
        said = triode.result
        assert (said.model_type, said.topology) == (MODEL_TYPE_KOREN, TOPOLOGY_TRIODE)
        assert isinstance(said.model, TubeModelProtocol)
        assert set(said.params) == set(TRIODE_SET)
        assert said.n_points == sum(p["ia"] > 0.1 for p in triode.points)
        assert 0 <= said.rms_error <= said.max_error < 0.01
        assert (said.rms_ig2, said.max_ig2) == (None, None)

    def test_of_a_pentode(self, pentode: Fitted) -> None:
        said = pentode.result
        assert (said.model_type, said.topology) == (MODEL_TYPE_KOREN, TOPOLOGY_PENTODE)
        assert isinstance(said.model, TubeModelProtocol)
        assert set(said.params) == set(PENTODE_SET)
        assert 0 <= said.rms_error <= said.max_error < 0.01
        assert 0 <= said.rms_ig2 <= said.max_ig2 < 0.01

    def test_a_pentode_in_triode_connection_is_fitted_as_a_triode(
            self, triode: Fitted) -> None:
        said = fit_koren(triode.points, TOPOLOGY_TRIODE_CONNECTED)
        assert said.topology == TOPOLOGY_TRIODE
        assert said.params == pytest.approx(triode.result.params)

    def test_no_screen_current_no_error_of_it(self, pentode: Fitted) -> None:
        said = fit_koren([{**p, "ig2": 0.0} for p in pentode.points], TOPOLOGY_PENTODE)
        assert said.rms_ig2 is None

    @pytest.mark.parametrize("topology", [TOPOLOGY_TRIODE, TOPOLOGY_PENTODE])
    @pytest.mark.parametrize("ia, count", [(10.0, 5), (0.01, 50)],
                             ids=["five points", "no current"])
    def test_too_little_to_fit_is_refused(self, topology: str, ia: float,
                                          count: int) -> None:
        point = {"ua": 200.0, "ug1": -5.0, "ug2": 250.0, "ia": ia, "ig2": 2.0}
        with pytest.raises(RuntimeError, match="Not enough"):
            fit_koren([point] * count, topology)
