"""The ``.sub`` a user takes away draws the currents the program shows.

Its equations are written out a second time, in the language of SPICE, one text
for every kind of model and each of its variants. A term forgotten there is
seen by nobody until the stage is built: the fit in the header stays good.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, List, Tuple

import pytest

import lm19.dempwolf        # noqa: F401  (each registers its kind of model)
import lm19.reefman         # noqa: F401
import lm19.tube_sim        # noqa: F401
from lm19.constants import MODEL_TYPE_DEMPWOLF, MODEL_TYPE_REEFMAN, TOPOLOGY_PENTODE
from lm19.spice_export import export_spice_from_model
from lm19.tube_model_base import MODEL_REGISTRY, list_all_tubes
from lm19.tube_params import REEFMAN_BEAM, REEFMAN_TYPES, REEFMAN_VARIABLE_MU
from tests._sub_text import currents_of

# from the knee to twice a working voltage; the screen at two levels
ANODE_V = (15.0, 60.0, 150.0, 250.0, 420.0)
SCREEN_V = (120.0, 250.0)
# the grid, as a share of what closes the tube: up to the bend and beyond
OF_THE_CUT_OFF = (0.1, 0.45, 0.8, 1.0, 1.4)
# Nearer to its cathode the grid takes a current of its own: in the file it is
# that of a diode, in the model of Dempwolf it is taken from the anode's.
TAKES_NONE_V = -0.7
# the parameters are written out with four figures after the point
APART, APART_MA = 1e-3, 1e-3

PUBLISHED = [(kind, tube) for kind in MODEL_REGISTRY for tube in list_all_tubes(kind)]


def _points_of(model: Any) -> List[Tuple[float, float, float]]:
    mu = model.params_dict()["mu"]
    screens = SCREEN_V if model.topology == TOPOLOGY_PENTODE else (0.0,)
    return [(ua, min(-share * (ug2 or ua) / mu, TAKES_NONE_V), ug2)
            for ua in ANODE_V for ug2 in screens for share in OF_THE_CUT_OFF]


def _the_text_draws_what_the_model_does(model: Any, folder: Path) -> None:
    path = folder / "tube.sub"
    export_spice_from_model(str(path), model)
    text = path.read_text(encoding="utf-8")
    whole = 0.0
    for ua, ug1, ug2 in _points_of(model):
        ia, ig2 = currents_of(text, ua, ug1, ug2)
        assert ia == pytest.approx(model.ia(ua, ug1, ug2), rel=APART, abs=APART_MA), (ua, ug1, ug2)
        assert ig2 == pytest.approx(model.ig2(ua, ug1, ug2), rel=APART, abs=APART_MA), (ua, ug1, ug2)
        whole = max(whole, ia)
    assert whole > 1.0, "a tube that draws nothing is compared with nothing"


@pytest.mark.parametrize("kind, tube", PUBLISHED)
def test_of_every_published_model(kind: str, tube: str, tmp_path: Path) -> None:
    _the_text_draws_what_the_model_does(MODEL_REGISTRY[kind].loader(tube), tmp_path)


@pytest.mark.parametrize("variant", sorted(REEFMAN_TYPES))
def test_of_every_variant_of_the_reefman_one(variant: str, tmp_path: Path) -> None:
    """... with everything the variant adds away from nothing."""
    model = MODEL_REGISTRY[MODEL_TYPE_REEFMAN].loader("EL84")
    core = model.reefman
    added = dict(Sc=0.04, ap=0.05, w=20.0, nu=1.5, lam=4.0) if variant in REEFMAN_BEAM else dict(Sc=0.0)
    if variant in REEFMAN_VARIABLE_MU:
        added.update(mu_b=0.6 * core.mu, ex_b=1.2 * core.ex, svar=0.3)
    _the_text_draws_what_the_model_does(
        replace(model, reefman=replace(core, type=variant, **added)), tmp_path)


def test_of_a_dempwolf_triode_whose_bend_widens(tmp_path: Path) -> None:
    """The published one bends alike at every anode voltage, a fitted one
    does not."""
    model = MODEL_REGISTRY[MODEL_TYPE_DEMPWOLF].loader("12AX7")
    _the_text_draws_what_the_model_does(
        replace(model, dempwolf=replace(model.dempwolf, Kw=2e-3)), tmp_path)


@pytest.mark.parametrize("yields", [0.0, 3.0])
def test_of_a_dempwolf_beam_tetrode(yields: float, tmp_path: Path) -> None:
    """... with the secondary emission of its anode and without."""
    model = MODEL_REGISTRY[MODEL_TYPE_DEMPWOLF].loader("6L6")
    beam = replace(model.dempwolf, sigma=yields, Ks=1.5, lam=1.2, nu=2.0, w=5.0)
    _the_text_draws_what_the_model_does(replace(model, dempwolf=beam), tmp_path)
