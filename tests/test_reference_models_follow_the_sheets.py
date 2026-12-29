"""The reference models stand where the data sheets put their tubes.

A reference set is drawn over measurements as "the tube of the book",
is what the simulated tester plugs in and what an amplifier is computed
from before anything is measured. A set that misses the printed current
twofold is none of these, and nothing else in the program would notice:
every formula around it works.

Compared with: every static point of a single tube the catalogue holds
for the tube of a set — all sheets, not only the ones a set was made from
— with the voltages taken from the cathode, the rest currents of the
printed push-pull stages, and the resistance-coupled stages the Philips
sheets print with their gain and distortion. The stages are the check of
what lies between the points: no set was fitted to them.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
import re
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

import lm19.dempwolf  # noqa: F401  (registers its models)
import lm19.reefman  # noqa: F401
import lm19.tube_sim  # noqa: F401
from lm19.config import load_lamps
from lm19.constants import (
    MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_KOREN,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19 import koren
from lm19.koren import (
    _koren_ia,
    _koren_ia_pentode,
    _koren_ig2_pentode,
)
from lm19.tube_catalog import MODE_CIRCUIT_SINGLE
from lm19.tube_model_base import MODEL_REGISTRY
from lm19.tube_params import (
    TubeRefParams,
    list_tubes,
    lookup_tube,
    reference_borrowed_from,
)


def _tool() -> ModuleType:
    """tools/refit_reference_models.py: it reads the points of the sheets
    the way they are printed."""
    name = "refit_reference_models"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, PROJECT_ROOT / "tools" / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


refit = _tool()
RECIPES = {recipe.key: recipe for recipe in refit.RECIPES}

# Sets that are not made by the tool: they stood at the points of their
# sheets as they were. A new set belongs into a recipe, or here.
NOT_REFITTED = {"12AU7", "6SL7", "EF86", "6550", "KT120",
                "300B", "2A3", "845", "211"}
# the sheet of this tube prints no static point with a current
NO_POINT = {"KT120"}

KOREN_SETS = [key for key in list_tubes() if lookup_tube(key).koren is not None]
WITH_POINTS = [key for key in KOREN_SETS if key not in NO_POINT]


def _has_a_set_of_its_own(entry: str) -> bool:
    ref = lookup_tube(entry)
    return (ref is not None and ref.koren is not None
            and reference_borrowed_from(entry) is None)


CARDS_WITH_A_SET = [card for card in load_lamps()
                    if _has_a_set_of_its_own(card.tube_type)]
assert len(CARDS_WITH_A_SET) >= 45


def _ref(key: str) -> TubeRefParams:
    ref = lookup_tube(key)
    assert ref is not None and ref.koren is not None
    return ref


def _numbers(key: str) -> List[float]:
    koren = _ref(key).koren
    return [koren.mu, koren.ex, koren.kg1, koren.kp, koren.kvb]


@lru_cache(maxsize=None)
def _points(key: str) -> Tuple[object, ...]:
    """Every static point of every sheet of the tube of a set."""
    own = RECIPES.get(key)
    recipe = refit.Recipe(
        key, own.tube if own else key, ("",),
        common_cathode_resistor=own.common_cathode_resistor if own else False)
    return tuple(refit.sheet_points(recipe))


def _ratios(key: str, point: object) -> Dict[str, Optional[float]]:
    got = refit.values_at(_numbers(key), _ref(key).topology, point,
                          _ref(key).koren.kg2)
    return {
        "ia": got["ia"] / point.ia,
        "s": got["s"] / point.s if point.s else None,
        "ig2": got["ig2"] / point.ig2 if point.ig2 and "ig2" in got else None,
    }


class TestEverySetHasAnOrigin:

    def test_recipes_and_the_kept_sets_are_all_there_is(self) -> None:
        assert set(RECIPES) | NOT_REFITTED == set(KOREN_SETS)
        assert not set(RECIPES) & NOT_REFITTED

    def test_the_source_of_a_set_names_the_sheets_of_its_recipe(self) -> None:
        raw = json.loads((PROJECT_ROOT / "config" / "tube_params.json")
                         .read_text("utf-8"))["tubes"]
        for key, recipe in RECIPES.items():
            source = raw[key]["source"]
            documents = {(mode.source.doc, mode.source.url)
                         for mode in refit.catalogue().tubes[recipe.tube].modes
                         if mode.source.doc.startswith(recipe.docs)}
            assert any(f"{doc}, {url}" in source for doc, url in documents), (key, source)
            if recipe.shape is not None:
                assert recipe.shape[1] in source, (key, source)
            assert ("of the sheet" in source) == bool(recipe.curves), (key, source)


class TestTheCapacitances:
    """No measurement gives them: an exported file carries these, so each
    set says which document they are from, and they are those of a tube."""

    RAW = json.loads((PROJECT_ROOT / "config" / "tube_params.json")
                     .read_text("utf-8"))["tubes"]
    # no data sheet of this tube prints any
    WITHOUT = {"6N7S"}
    # their sheets print no anode to the rest
    NO_OUTPUT = {"PCL86_pentode", "ECL86_pentode"}

    def test_every_set_has_them_and_names_the_document(self) -> None:
        assert {key for key, item in self.RAW.items()
                if "caps_pF" not in item} == self.WITHOUT
        # ... and its address: a name alone does not lead a reader to it
        assert [key for key, item in self.RAW.items() if "caps_pF" in item
                and not re.search(r"[a-z]\.[a-z]{2,3}/", item["caps_pF"].get("_source", ""))] == []

    @pytest.mark.parametrize("key", [k for k in list_tubes() if k != "6N7S"])
    def test_they_are_of_the_size_a_tube_has(self, key: str) -> None:
        ref = lookup_tube(key)
        caps = ref.caps
        if ref.topology != TOPOLOGY_PENTODE:
            assert all(0.2 < value < 20.0 for value in (caps.ccg, caps.cgp, caps.ccp)), caps
            assert not (caps.ccg1 or caps.cpg1)
            return
        # the screen is there to keep the anode away from the grid
        assert 3.0 < caps.ccg1 < 30.0 and 0.0 < caps.cpg1 < 0.15 * caps.ccg1, caps
        assert (caps.ccp == 0.0) == (key in self.NO_OUTPUT), caps
        assert caps.ccp < 15.0 and not (caps.ccg or caps.cgp)


class TestTheKorenSets:

    # over all 177 printed points: 0.73 (6550, g2 on the anode) .. 1.28
    IA = (0.70, 1.32)
    # 0.83 .. 1.24, and 1.42 for a pentode tied as a triode (6SJ7)
    S = (0.80, 1.30)
    S_TIED = (0.80, 1.45)
    # Ig2 at every printed point and every reading of a screen curve: 0.43
    # (ECL82 at -22.4 V) .. 1.70 (6550 at 400 V on the anode)
    IG2 = (0.40, 1.75)
    # ... and over all of them of one tube
    IG2_MEAN = (0.75, 1.25)
    # The formula has one number for the screen. A KT88 draws 3 mA at its
    # nominal point and 48 near the danger, at zero bias: the set stands
    # between the two, and over the first.
    IG2_BEYOND = {("KT88", 3.0): 2.5}

    @pytest.mark.parametrize("key", WITH_POINTS)
    def test_the_current_and_the_slope_at_every_printed_point(
            self, key: str) -> None:
        for point in _points(key):
            found = _ratios(key, point)
            assert self.IA[0] < found["ia"] < self.IA[1], (point, found)
            if found["s"] is not None:
                low, high = self.S_TIED if point.tied else self.S
                assert low < found["s"] < high, (point, found)

    def test_the_sets_are_not_shifted_to_one_side(self) -> None:
        found = [_ratios(key, point)["ia"]
                 for key in WITH_POINTS for point in _points(key)]
        assert len(found) > 150
        assert 0.97 < float(np.median(found)) < 1.06

    @staticmethod
    def _screen(key: str, ug1: float, ug2: float) -> float:
        koren = _ref(key).koren
        return 1000.0 * float(_koren_ig2_pentode(
            np.float64(ug1), np.float64(ug2), koren.mu, koren.ex, koren.kg2))

    @pytest.mark.parametrize("key", [
        key for key in WITH_POINTS if lookup_tube(key).topology == TOPOLOGY_PENTODE])
    def test_the_screen_current_wherever_the_sheets_give_one(self, key: str) -> None:
        recipe = RECIPES.get(key) or refit.Recipe(key, key, ("",))
        readings = refit.screen_readings(recipe, _points(key))
        assert readings
        found = [self._screen(key, ug1, ug2) / ig2 for ug1, ug2, ig2 in readings]
        for (_, _, ig2), ratio in zip(readings, found):
            if (key, ig2) in self.IG2_BEYOND:
                assert ratio == pytest.approx(self.IG2_BEYOND[key, ig2], rel=0.1)
                continue
            assert self.IG2[0] < ratio < self.IG2[1], (ig2, ratio)
        mean = float(np.exp(np.mean(np.log(found))))
        assert self.IG2_MEAN[0] < mean < self.IG2_MEAN[1], mean

    @pytest.mark.parametrize("key", sorted(
        key for key, recipe in RECIPES.items() if recipe.screen_curve))
    def test_the_screen_is_not_made_harmless_at_zero_bias(self, key: str) -> None:
        """Where a scan overloads a screen: there the set may not draw less
        than half of what the curve of the sheet shows."""
        zero = [(ug2, ig2) for _, ug1, ug2, ig2 in RECIPES[key].screen_curve if ug1 == 0.0]
        assert zero
        for ug2, ig2 in zero:
            assert 0.5 < self._screen(key, 0.0, ug2) / ig2 < 1.3, (ug2, ig2)

    # (Ug1, Ug2, Ig2) at 250 V on the anode, off curves no set was made from
    SCREEN_CURVES_UNUSED = {
        # Tung-Sol 6L6GC (1960), p. 8
        "6L6": ((0.0, 150.0, 5.3), (0.0, 250.0, 13.4), (0.0, 300.0, 18.2), (0.0, 400.0, 29.7)),
        # General Electric 6V6-GT ET-T914 (1955), p. 5
        "6V6": ((0.0, 150.0, 4.0), (0.0, 200.0, 7.0), (0.0, 250.0, 10.8), (-10.0, 250.0, 5.9)),
        # Tung-Sol 6550 (1963), p. 5
        "6550": ((0.0, 300.0, 44.0), (-10.0, 300.0, 27.0), (-20.0, 300.0, 12.5)),
        # Tung-Sol 6AQ5/6AQ5A (1959), p. 4
        "EL90": ((0.0, 250.0, 7.0),),
    }

    @pytest.mark.parametrize("key", sorted(SCREEN_CURVES_UNUSED))
    def test_the_screen_near_zero_bias_where_no_set_was_made_from_it(self, key: str) -> None:
        """0.66 (6L6 at 400 V) .. 1.59 (EL90): where a screen is overloaded
        the sets are right in size, the printed points being at -8 to -18 V."""
        recipe = RECIPES.get(key)
        assert recipe is None or not recipe.screen_curve
        found = {at[:2]: self._screen(key, *at[:2]) / at[2]
                 for at in self.SCREEN_CURVES_UNUSED[key]}
        assert all(0.6 < ratio < 1.65 for ratio in found.values()), found

    @pytest.mark.parametrize("key", sorted(
        key for key, recipe in RECIPES.items() if recipe.curves))
    def test_a_set_follows_the_curves_it_was_read_off(self, key: str) -> None:
        """Typically within 4 to 14 %; single readings near the cut-off are
        a matter of a tenth of a milliampere."""
        ratios = []
        for ua, ug1, ug2, ia in RECIPES[key].curves:
            found = float(refit._ia(_numbers(key), _ref(key).topology,
                                    np.float64(ua), np.float64(ug1), np.float64(ug2)))
            ratios.append(math.log(found / ia))
        assert float(np.sqrt(np.mean(np.square(ratios)))) < 0.2, np.exp(ratios)

    @pytest.mark.parametrize("card", CARDS_WITH_A_SET, ids=lambda c: c.tube_type)
    def test_the_current_at_the_point_of_a_card(self, card: object) -> None:
        """What the simulated tester would measure where the program sends
        a tube of this card: within a quarter of the card."""
        ref = lookup_tube(card.tube_type)
        ua, ug1, ug2 = (np.float64(v) for v in (card.ua, card.ug1, card.ug2))
        ia = float(refit._ia(_numbers(ref.name), ref.topology, ua, ug1, ug2))
        assert ia == pytest.approx(card.ia, rel=0.25)


def _push_pull_rests() -> List[Tuple[str, str, object]]:
    """Set, connection and the point one tube rests at, of every push-pull
    mode the sheets print with its bias."""
    found = []
    for key in WITH_POINTS:
        tube = RECIPES[key].tube if key in RECIPES else key
        triode = _ref(key).topology != TOPOLOGY_PENTODE
        for mode in refit.catalogue().tubes[tube].modes:
            v = mode.values
            tied = mode.connection == TOPOLOGY_TRIODE_CONNECTED
            if (mode.circuit == MODE_CIRCUIT_SINGLE
                    or (mode.connection == TOPOLOGY_TRIODE) != triode
                    or None in (v.get("ua"), v.get("ug1"), v.get("ia"))
                    or not (triode or tied or v.get("ug2"))):
                continue
            ug2 = v["ua"] if tied else v.get("ug2") or 0.0
            found.append((key, mode.connection, refit.SheetPoint(
                v["ua"], v["ug1"], ug2, v["ia"], None, None, None, None, tied)))
    return found


class TestThePushPullStagesAtRest:
    """Biased far below the points the sets were made from, many of them at
    twice the voltage and more. None of these was taken into a fit."""

    RESTS = _push_pull_rests()
    IA = {
        TOPOLOGY_PENTODE: (0.75, 1.30),  # 0.79 (6F6) .. 1.26 (EL34)
        # 0.76 (KT88) .. 1.46 for the 6550 and 1.69 for the KT77 of GEC, whose
        # set stands at the level of another maker's sheet
        TOPOLOGY_TRIODE_CONNECTED: (0.70, 1.75),
        # 0.77 .. 1.17, and 0.49 for a 211 all but cut off: 10 mA at 1250 V
        TOPOLOGY_TRIODE: (0.45, 1.25),
    }

    def test_there_are_some_of_every_connection(self) -> None:
        assert len(self.RESTS) > 40
        assert {connection for _, connection, _ in self.RESTS} == set(self.IA)

    @pytest.mark.parametrize("connection", sorted(IA))
    def test_the_current_one_tube_rests_at(self, connection: str) -> None:
        found = {(key, point.ua, point.ug1): _ratios(key, point)["ia"]
                 for key, kind, point in self.RESTS if kind == connection}
        low, high = self.IA[connection]
        assert {at: ratio for at, ratio in found.items() if not low < ratio < high} == {}
        assert 0.85 < float(np.median(list(found.values()))) < 1.15


def _scan_of(key: str) -> List[np.ndarray]:
    """Ua, Ug1, Ug2 of a grid the tube of a set conducts on, and the
    currents the set gives there, in amperes."""
    mu, ex, kg1, kp, kvb = _numbers(key)
    screen = 250.0
    ua, ug1 = (axis.ravel() for axis in np.meshgrid(
        np.linspace(50.0, 300.0, 6), -screen / mu * np.linspace(0.1, 0.9, 5)))
    ug2 = np.full_like(ua, screen)
    if _ref(key).topology != TOPOLOGY_PENTODE:
        return [ua, ug1, _koren_ia(ua, ug1, mu, ex, kg1, kp, kvb)]
    return [ua, ug1, ug2, _koren_ia_pentode(ua, ug1, ug2, mu, ex, kg1, kp, kvb),
            _koren_ig2_pentode(ug1, ug2, mu, ex, _ref(key).koren.kg2)]


class TestAFitCanReachTheSets:
    """A fit keeps its numbers within ranges. A reference set outside them
    is cut on its way into the fit as a start, and the tube it describes
    cannot be fitted: an ECC83 has a Kvb of 10 460, a 6AC7 a Kg2 of 400."""

    @pytest.mark.parametrize("key", KOREN_SETS)
    def test_a_scan_of_the_set_started_from_it_gives_it_back(
            self, key: str) -> None:
        pentode = _ref(key).topology == TOPOLOGY_PENTODE
        fit = koren._fit_pentode_scipy if pentode else koren._fit_koren_scipy
        found, _, _ = fit(*_scan_of(key), ref_koren=_ref(key).koren)
        wanted = _numbers(key) + ([_ref(key).koren.kg2] if pentode else [])
        assert list(found) == pytest.approx(wanted, rel=1e-3)

    def test_the_fit_of_a_triode_keeps_to_its_ranges(self, monkeypatch) -> None:
        asked = []

        def narrow(mu_start: float) -> Tuple[List[float], List[float]]:
            asked.append(mu_start)
            return [90.0, 0.8, 10.0, 20.0, 0.5], [95.0, 3.5, 5e4, 3000.0, 2e4]

        monkeypatch.setattr(koren, "_triode_ranges", narrow)
        start = dataclasses.replace(_ref("12AX7").koren, mu=80.0)
        found, _, _ = koren._fit_koren_scipy(*_scan_of("12AX7"), ref_koren=start)
        # (that of the reference is one of the starts, and each has its ranges)
        assert start.mu in asked
        assert 90.0 <= found[0] <= 95.0 + 1e-6

    def test_the_fit_of_a_pentode_keeps_to_its_ranges(self, monkeypatch) -> None:
        monkeypatch.setattr(koren, "_PENTODE_RANGES", (
            [2.0, 0.8, 10.0, 10.0, 1.0, 700.0], [500.0, 3.5, 5e4, 3000.0, 500.0, 900.0]))
        start = dataclasses.replace(_ref("6AC7").koren, kg2=4500.0)
        found, _, _ = koren._fit_pentode_scipy(*_scan_of("6AC7"), ref_koren=start)
        assert 700.0 <= found[5] <= 900.0 + 1e-6

    def test_the_tool_makes_no_triode_set_beyond_them(self) -> None:
        for mu in (3.0, 20.0, 100.0):
            low, high = koren._triode_ranges(mu)
            assert (low[4], high[4]) == (refit._TRIODE_KVB_MIN, refit._TRIODE_KVB_MAX)


class TestTheOtherModelsOfTheTubes:

    KINDS = [(kind, key) for kind, info in MODEL_REGISTRY.items()
             if kind != MODEL_TYPE_KOREN for key in info.list_tubes()]

    # Published sets of one measured tube each, kept as published: 0.57 (the
    # 12AX7 of the Dempwolf paper at 100 V), 0.61 (EF86) .. 1.12. The two
    # Dempwolf pentodes are brought to the level of their sheets.
    MEASURED = (0.55, 1.2)
    TO_THE_SHEET = (0.9, 1.1)

    @pytest.mark.parametrize("kind, key", KINDS)
    def test_the_current_at_the_printed_points(self, kind: str, key: str) -> None:
        fitted = (kind == MODEL_TYPE_DEMPWOLF
                  and key in {recipe.key for recipe in refit.DEMPWOLF_RECIPES})
        low, high = self.TO_THE_SHEET if fitted else self.MEASURED
        model = MODEL_REGISTRY[kind].loader(key)
        for point in _points(key):
            if point.tied:
                continue
            ia = model.ia(point.ua, point.ug1, point.ug2)
            assert low < ia / point.ia < high, (point, ia)

    @pytest.mark.parametrize("kind, key", KINDS)
    def test_the_current_does_not_fall_with_the_anode_voltage(
            self, kind: str, key: str) -> None:
        """Past the knee the curve of a tube is flat or rises; a model
        that falls there invents a negative resistance."""
        model = MODEL_REGISTRY[kind].loader(key)
        point = next(p for p in _points(key) if not p.tied)
        curve = [model.ia(float(ua), point.ug1, point.ug2)
                 for ua in np.linspace(0.4, 1.5, 23) * point.ua]
        top = 0.0
        for ia in curve:
            top = max(top, ia)
            assert ia > 0.95 * top


# ── stages the sheets print ────────────────────────────────────────────

# (supply V, anode resistor kOhm, next grid resistor kOhm, cathode resistor
#  Ohm, anode current mA, gain, output V rms, total distortion %)
Stage = Tuple[float, float, float, float, float, float, float, float]

STAGES: Dict[str, Tuple[Stage, ...]] = {
    # Philips ECC83 (1970), p. 3
    "12AX7": (
        (200, 47, 150, 1500, 0.86, 34, 18, 8.5), (250, 47, 150, 1200, 1.18, 37.5, 23, 7.0),
        (300, 47, 150, 1000, 1.55, 40, 26, 5.0), (350, 47, 150, 820, 1.98, 42.5, 33, 4.4),
        (400, 47, 150, 680, 2.45, 44, 37, 3.6),
        (200, 100, 330, 1800, 0.65, 50, 20, 4.8), (250, 100, 330, 1500, 0.86, 54.5, 26, 3.9),
        (300, 100, 330, 1200, 1.11, 57, 30, 2.7), (350, 100, 330, 1000, 1.40, 61, 36, 2.2),
        (400, 100, 330, 820, 1.72, 63, 38, 1.7),
        (200, 220, 680, 3300, 0.36, 56, 24, 4.6), (250, 220, 680, 2700, 0.48, 66.5, 28, 3.4),
        (300, 220, 680, 2200, 0.63, 72, 36, 2.6), (350, 220, 680, 1500, 0.85, 75.5, 37, 1.6),
        (400, 220, 680, 1200, 1.02, 76.5, 38, 1.1)),
    # Philips ECC82 (1969), p. 3, from 200 V up: below, the printed
    # distortion is that of a stage driven to its cut-off
    "12AU7": (
        (200, 47, 150, 1200, 2.41, 13.5, 26, 6.3), (250, 47, 150, 1200, 3.02, 13.5, 34, 6.4),
        (300, 47, 150, 1200, 3.65, 13.5, 43, 6.5), (400, 47, 150, 1200, 5.00, 13.5, 59, 6.7),
        (200, 100, 330, 2200, 1.30, 14, 25, 5.8), (250, 100, 330, 2200, 1.63, 14, 32, 5.9),
        (300, 100, 330, 2200, 1.97, 14, 41, 6.0), (400, 100, 330, 2200, 2.62, 14, 57, 6.2),
        (200, 220, 680, 3900, 0.66, 14.5, 22, 4.7), (250, 220, 680, 3900, 0.82, 14.5, 28, 4.8),
        (300, 220, 680, 3900, 0.98, 14.5, 36, 4.9), (400, 220, 680, 3900, 1.31, 14.5, 50, 5.1)),
    # Philips ECL86 (1970), p. 3
    "ECL86_triode": (
        (200, 220, 680, 2600, 0.42, 66, 3.2, 0.6), (250, 220, 680, 1750, 0.60, 70, 3.2, 0.4),
        (250, 220, 10000, 1750, 0.60, 75, 5.0, 0.4), (300, 220, 10000, 1200, 0.80, 80, 9.0, 0.4)),
    # Philips ECL82 (1969), p. 3
    "ECL82_triode": (
        (200, 220, 680, 2200, 0.52, 52, 26, 1.6), (170, 220, 680, 2700, 0.43, 51, 25, 2.3)),
}


def _bisect(above: object, low: float, high: float) -> float:
    for _ in range(60):
        middle = (low + high) / 2.0
        if above(middle):
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def _computed(key: str, stage: Stage) -> Tuple[float, float, float]:
    """Anode current, gain and distortion of a set in a printed stage,
    driven to the printed output."""
    supply, ra, next_grid, rk, _, gain_printed, output, _ = stage
    numbers = _numbers(key)

    def ia(ua: float, ug1: float) -> float:
        return 1000.0 * float(_koren_ia(np.float64(ua), np.float64(ug1), *numbers))

    dc = ra + rk / 1000.0
    rest = _bisect(lambda i: ia(supply - i * dc, -i * rk / 1000.0) > i, 0.0, supply / dc)
    ua0, ug0 = supply - rest * dc, -rest * rk / 1000.0
    load = ra * next_grid / (ra + next_grid)
    phase = 2.0 * math.pi * np.arange(48) / 48.0

    def harmonics(drive: float) -> np.ndarray:
        swing = [_bisect(lambda du: ia(ua0 + du, ug0 + drive * math.sin(x)) < rest - du / load,
                         1e-6 - ua0, rest * load) for x in phase]
        return np.abs(np.fft.rfft(swing)) * 2.0 / len(phase)

    wanted = output * math.sqrt(2.0)
    drive = wanted / gain_printed
    for _ in range(8):
        drive *= wanted / harmonics(drive)[1]
    found = harmonics(drive)
    return rest, found[1] / drive, 100.0 * float(np.sqrt((found[2:10] ** 2).sum())) / found[1]


@pytest.mark.timeout(60)
class TestThePrintedStages:

    # the distortion over all stages of a sheet, as a factor either way: a
    # matter of the curvature alone. The triode of the ECL82 distorts 1.6
    # times what its sheet says.
    DISTORTION = {"12AX7": 1.25, "12AU7": 1.25, "ECL86_triode": 1.25,
                  "ECL82_triode": 1.75}
    IN_ONE_STAGE = 1.8

    @pytest.mark.parametrize("key", sorted(STAGES))
    def test_current_gain_and_distortion(self, key: str) -> None:
        ratios = []
        for stage in STAGES[key]:
            current, gain, distortion = _computed(key, stage)
            assert current == pytest.approx(stage[4], rel=0.08), stage
            assert gain == pytest.approx(stage[5], rel=0.15), stage
            ratios.append(distortion / stage[7])
            assert 1 / self.IN_ONE_STAGE < ratios[-1] < self.IN_ONE_STAGE, (
                stage, distortion)
        mean = float(np.exp(np.mean(np.log(ratios))))
        assert 1 / self.DISTORTION[key] < mean < self.DISTORTION[key], mean

    def test_the_mutual_characteristic_of_the_ecc83(self) -> None:
        """Philips ECC83 (1970), p. 6, read at every half volt."""
        numbers = _numbers("12AX7")
        for ua, read in ((250.0, (5.75, 4.5, 3.3, 2.2, 1.2, 0.53, 0.17)),
                         (100.0, (2.13, 1.2, 0.5, 0.1))):
            for step, ia in enumerate(read):
                found = 1000.0 * float(_koren_ia(
                    np.float64(ua), np.float64(-0.5 * step), *numbers))
                assert found == pytest.approx(ia, rel=0.08, abs=0.02), (ua, step)


class TestTheToolMakesTheStoredSets:
    """What the tool prints is what the config holds: for one set of each
    way of making them."""

    @pytest.mark.timeout(120)
    @pytest.mark.parametrize("key", ["12AX7", "6N3P", "EL95", "6V6", "EL84"])
    def test_a_refit_gives_the_stored_numbers(self, key: str) -> None:
        if not (refit.TUBELIB.exists() and refit.TUBE_IM.exists()):
            pytest.skip("the model libraries are not in this checkout")
        stored = {name: value for name, value in vars(_ref(key).koren).items()
                  if value is not None}
        made = refit.refit(RECIPES[key])
        assert set(made) == set(stored)
        for name, value in made.items():
            assert value == pytest.approx(stored[name], rel=2e-3), name

    def test_a_point_printed_from_the_supply_is_taken_from_the_cathode(self) -> None:
        """ECL82: 200 V of supply over 330 Ohm and 42.8 mA."""
        points = refit.sheet_points(refit.Recipe(
            "ECL82_pentode", "ECL82", ("Philips ECL82 (1969)",)))
        raised = next(p for p in points if p.ia == 35.0)
        assert raised.ua == pytest.approx(200.0 - 0.33 * 42.8, abs=0.05)
        assert raised.ug1 == pytest.approx(-0.33 * 42.8, abs=0.05)
