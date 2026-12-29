"""A model fitted to a real scan is fitted once per process and handed
out as a copy (``tests/_real_data.py``).

The tests that only use such a model asked for the same fit again in
every test; a fit takes seconds. The cache must not change what they
see: every caller gets the result the fitter gave, and a model one test
changed is not the model the next one gets.
"""
from __future__ import annotations

from typing import Dict, List

import pytest

from lm19.constants import (
    MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_KOREN,
    MODEL_TYPE_REEFMAN,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
)
from tests import _real_data
from tests._real_data import (
    EL84_ER_L1_PENT,
    EL84_SOVTEK_L1_PENT,
    PENTODE_6P1P,
    converted_path,
)


class _Result:
    """What a fitter returns, as far as the cache goes."""

    def __init__(self, points: List[Dict], topology: str) -> None:
        self.count = len(points)
        self.topology = topology
        self.model = {"mu": 19.0}


@pytest.fixture
def fitters(monkeypatch: pytest.MonkeyPatch) -> Dict[str, list]:
    """Stand-ins for the two fitters that count their calls; the cache
    starts empty and is emptied again after the test."""
    calls: Dict[str, list] = {MODEL_TYPE_DEMPWOLF: [], MODEL_TYPE_REEFMAN: []}

    def fitter(model_type: str):
        if model_type not in calls:
            raise ValueError(model_type)

        def fit(points: List[Dict], topology: str) -> _Result:
            calls[model_type].append((len(points), topology))
            return _Result(points, topology)
        return fit

    monkeypatch.setattr(_real_data, "_fitter", fitter)
    _real_data._fit.cache_clear()
    yield calls
    _real_data._fit.cache_clear()


class TestAFitIsMadeOnce:

    def test_the_same_fit_asked_twice_is_made_once(self, fitters) -> None:
        first = _real_data.real_fit(MODEL_TYPE_DEMPWOLF, EL84_SOVTEK_L1_PENT)
        second = _real_data.real_fit(MODEL_TYPE_DEMPWOLF, EL84_SOVTEK_L1_PENT)
        assert len(fitters[MODEL_TYPE_DEMPWOLF]) == 1
        assert first.count == second.count == len(
            _real_data.real_points(EL84_SOVTEK_L1_PENT))

    def test_another_scan_fitter_or_topology_is_another_fit(
        self, fitters,
    ) -> None:
        _real_data.real_fit(MODEL_TYPE_DEMPWOLF, EL84_SOVTEK_L1_PENT)
        _real_data.real_fit(MODEL_TYPE_DEMPWOLF, EL84_ER_L1_PENT)
        _real_data.real_fit(MODEL_TYPE_REEFMAN, EL84_SOVTEK_L1_PENT)
        _real_data.real_fit(MODEL_TYPE_DEMPWOLF, EL84_SOVTEK_L1_PENT,
                            TOPOLOGY_TRIODE)
        assert len(fitters[MODEL_TYPE_DEMPWOLF]) == 3
        assert len(fitters[MODEL_TYPE_REEFMAN]) == 1
        # each was given the points of its own scan and its topology
        assert fitters[MODEL_TYPE_DEMPWOLF] == [
            (len(_real_data.real_points(EL84_SOVTEK_L1_PENT)), TOPOLOGY_PENTODE),
            (len(_real_data.real_points(EL84_ER_L1_PENT)), TOPOLOGY_PENTODE),
            (len(_real_data.real_points(EL84_SOVTEK_L1_PENT)), TOPOLOGY_TRIODE)]

    def test_a_pentode_is_what_is_fitted_unless_told(self, fitters) -> None:
        assert _real_data.real_fit(
            MODEL_TYPE_REEFMAN, PENTODE_6P1P).topology == TOPOLOGY_PENTODE

    def test_a_model_type_without_a_fitter_is_refused(self, fitters) -> None:
        with pytest.raises(ValueError):
            _real_data.real_fit(MODEL_TYPE_KOREN, EL84_SOVTEK_L1_PENT)


class TestEveryCallerHasItsOwnCopy:

    def test_a_result_one_test_changed_is_not_handed_to_the_next(
        self, fitters,
    ) -> None:
        first = _real_data.real_fit(MODEL_TYPE_DEMPWOLF, EL84_SOVTEK_L1_PENT)
        first.model["mu"] = -1.0
        first.count = 0
        second = _real_data.real_fit(MODEL_TYPE_DEMPWOLF, EL84_SOVTEK_L1_PENT)
        assert second is not first and second.model is not first.model
        assert second.model == {"mu": 19.0} and second.count > 0

    def test_points_one_test_changed_are_not_handed_to_the_next(
        self,
    ) -> None:
        first = _real_data.real_points(EL84_SOVTEK_L1_PENT)
        untouched = dict(first[0])
        first[0]["ia"] = -1.0
        first.pop()
        second = _real_data.real_points(EL84_SOVTEK_L1_PENT)
        assert second[0] == untouched
        assert len(second) == len(first) + 1


class TestTheScansAreThere:

    @pytest.mark.parametrize("name", [EL84_SOVTEK_L1_PENT, EL84_ER_L1_PENT, PENTODE_6P1P])
    def test_a_named_scan_is_a_file_with_points(self, name: str) -> None:
        assert converted_path(name).is_file()
        points = _real_data.real_points(name)
        assert len(points) > 100
        assert {"ua", "ug1", "ia"} <= set(points[0])

    def test_the_real_fitters_are_the_ones_of_the_program(self) -> None:
        from lm19.dempwolf import fit_dempwolf
        from lm19.reefman import fit_reefman

        assert _real_data._fitter(MODEL_TYPE_DEMPWOLF) is fit_dempwolf
        assert _real_data._fitter(MODEL_TYPE_REEFMAN) is fit_reefman
