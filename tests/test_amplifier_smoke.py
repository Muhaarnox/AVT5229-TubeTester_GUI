"""Smoke checks of the amplifier: a scan, its crossings with the line of the
load, the figures of the stage -- on the tubes of the catalogue, each held to
the same stage worked out by hand (tests/_fixtures.py).
"""

from __future__ import annotations

from typing import List, NamedTuple

import pytest

from lm19.amplifier import (
    CathodeFollowerLoadLine,
    ResistiveLoadLine,
    TransformerLoadLine,
    compute_distortion,
    compute_distortion_dft,
    compute_headroom,
    compute_imd,
    compute_stage_params,
    find_intersections,
    get_available_series,
    select_analysis_points,
    sweep_amplitude,
    sweep_ra,
)
from lm19.amplifier.constants import HD_METHOD_5POINT
from lm19.amplifier.distortion import load_per_anode, single_ended_figures
from lm19.config import load_lamps
from lm19.constants import TOPOLOGY_TRIODE
from lm19.tube_params import list_tubes, lookup_tube
from lm19.tube_sim import (
    PENTODE_PRESETS, ScanGrid, TubeModel, load_model, quick_pentode, quick_triode,
)
from tests._fixtures import LawTriode, make_triode_points, noisy, stage_of

pytestmark = [pytest.mark.smoke, pytest.mark.smoke_analysis]


# ═══════════════════════════════════════════════════════════════════
#  The whole chain
# ═══════════════════════════════════════════════════════════════════

class TestTheChainOfAStage:

    @pytest.mark.parametrize("tube, ub, ra, bias, ug2", [
        ("12AX7", 250.0, 100.0, -2.0, 0.0), ("12AU7", 250.0, 10.0, -8.0, 0.0),
        ("6SN7", 300.0, 15.0, -7.0, 0.0), ("EL84", 300.0, 5.0, -7.5, 250.0),
        ("EL34", 400.0, 3.5, -18.0, 250.0)])
    def test_from_the_scan_to_the_best_bias(self, tube: str, ub: float, ra: float,
                                            bias: float, ug2: float) -> None:
        model, points = (quick_pentode if ug2 else quick_triode)(tube)
        line = ResistiveLoadLine(ub, ra)
        crossings = find_intersections(points, line)
        read = compute_distortion(crossings, ug1_bias=bias)
        by_hand = stage_of(model, ub, ra, bias, read["half_swing"], ug2)
        assert read["ia_0"] == pytest.approx(by_hand["ia_0"], rel=0.02)
        assert read["pout_mw"] == pytest.approx(by_hand["pout_mw"], rel=0.03)
        # five ordinates on the coarse levels of a smoke scan: the order of it
        assert read["thd"] == pytest.approx(by_hand["thd"], rel=0.25)

        gain = compute_stage_params(crossings, line, ug1_bias=bias, points=points)["gain"]
        assert gain == pytest.approx(by_hand["gain"], rel=0.1)
        headroom = compute_headroom(crossings, ug1_bias=bias)
        assert headroom["max_swing"] <= read["half_swing"] + 1e-9
        assert compute_imd(crossings, ug1_bias=bias)["imd2"] > 0
        rows = sweep_amplitude(points, line, ug1_bias=bias, steps=10)
        assert rows[-1]["thd"] == pytest.approx(read["thd"])

    @pytest.mark.parametrize("tube, seed", [("12AU7", 42), ("EL84", 99)])
    def test_a_scan_with_the_noise_of_a_meter(self, tube: str, seed: int) -> None:
        """A percent on every reading moves the current at rest by less than
        two and leaves the distortion what it is."""
        pentode = tube == "EL84"
        _model, clean = (quick_pentode if pentode else quick_triode)(tube)
        line, bias = ((ResistiveLoadLine(300, 5.0), -7.5) if pentode
                      else (ResistiveLoadLine(250, 10.0), -8.0))
        quiet, rough = (compute_distortion(find_intersections(points, line), ug1_bias=bias)
                        for points in (clean, noisy(clean, sigma_pct=1.0, seed=seed)))
        assert rough["ia_0"] == pytest.approx(quiet["ia_0"], rel=0.02)
        assert rough["thd"] == pytest.approx(quiet["thd"], abs=2.0)


# ═══════════════════════════════════════════════════════════════════
#  Every tube with a reference set
# ═══════════════════════════════════════════════════════════════════

class _Stage(NamedTuple):
    """The tube behind a transformer, at rest where its sheet puts it."""
    model: TubeModel
    ua: float
    bias: float
    ug2: float

    @property
    def swing(self) -> float:
        """Half of the bias: well inside the grid the tube is driven by."""
        return max(0.4, -self.bias / 2.0)

    @property
    def load(self) -> float:
        """Twice and a half its own resistance for a triode, the load that
        uses its supply and current for a pentode."""
        if self.model.topology != TOPOLOGY_TRIODE:
            return self.ua / self.model.ia(self.ua, self.bias, self.ug2)
        slope = (self.model.ia(self.ua + 1.0, self.bias) - self.model.ia(self.ua - 1.0, self.bias))
        return 2.5 * 2.0 / slope

    @property
    def line(self) -> TransformerLoadLine:
        return TransformerLoadLine(ub=self.ua, ra_dc=0.01, ra_ac=self.load)

    def scan(self) -> List[dict]:
        """The grid over twice the swing either way, the anode to where the
        signal takes it."""
        top = min(0.0, self.bias + 2.0 * self.swing)
        step = self.swing / 5.0
        return self.model.generate_scan(ScanGrid(
            ua=(0.0, 2.5 * self.ua, self.ua / 25.0),
            ug1=(top - 20.0 * step, top, step),
            ug2=(self.ug2, self.ug2, 1.0)))


def _stage_of_the_catalogue(name: str) -> _Stage:
    """The working point of the card of a tube of this set; a set without a
    card rests at six tenths of its cutoff, at 250 V."""
    model, key = load_model(name), lookup_tube(name).name
    for card in load_lamps():
        reference = lookup_tube(card.tube_type)
        if reference is not None and reference.name == key and card.ug1 < 0:
            return _Stage(model, card.ua, card.ug1, card.ug2)
    pentode = model.topology != TOPOLOGY_TRIODE
    return _Stage(model, 250.0, -0.6 * 250.0 / lookup_tube(name).koren.mu,
                  250.0 if pentode else 0.0)


_KOREN_SETS = [name for name in list_tubes() if lookup_tube(name).koren]


class TestEveryTubeOfTheCatalogue:
    """Each set in the stage of its tube: behind a transformer, at the point
    of the card, driven by half the bias."""

    @pytest.mark.parametrize("name", _KOREN_SETS)
    def test_the_curves_and_the_model_give_its_stage(self, name: str) -> None:
        stage = _stage_of_the_catalogue(name)
        by_hand = stage_of(stage.model, stage.ua, stage.load, stage.bias, stage.swing,
                           stage.ug2, ra_dc=0.01)
        # what a stage like this is: class A, a few percent, no more than
        # half of what the supply gives goes out
        assert by_hand["thd"] < 30.0
        assert 0 < by_hand["pout_mw"] < 0.5 * by_hand["pdc_avg_mw"]

        modelled = compute_distortion_dft(stage.model, stage.line, ug1_bias=stage.bias,
                                          half_swing=stage.swing, ug2=stage.ug2)
        assert {key: modelled[key] for key in ("ia_0", "ua_0", "thd", "pout_mw")} == (
            pytest.approx({key: by_hand[key] for key in ("ia_0", "ua_0", "thd", "pout_mw")},
                          rel=0.005))

        read = single_ended_figures(HD_METHOD_5POINT, [], stage.line, stage.bias, stage.swing,
                                    points=stage.scan())
        assert read["half_swing"] == pytest.approx(stage.swing)
        assert read["ia_0"] == pytest.approx(by_hand["ia_0"], rel=0.01)
        assert read["pout_mw"] == pytest.approx(by_hand["pout_mw"], rel=0.02)
        assert read["thd"] == pytest.approx(by_hand["thd"], abs=1.5)


# ═══════════════════════════════════════════════════════════════════
#  Other stages
# ═══════════════════════════════════════════════════════════════════

class TestOtherStages:

    def test_a_triode_behind_a_transformer(self) -> None:
        """It rests almost at its supply, the signal takes the anode far
        above it, and the gain is that on the load of the signal."""
        points = make_triode_points(n_ua=79)
        line = TransformerLoadLine(ub=250, ra_dc=0.2, ra_ac=10.0)
        crossings = find_intersections(points, line, ug1_bias=-7.0)
        assert max(p["ua"] for p in crossings) > 280.0
        by_hand = stage_of(LawTriode(), 250.0, 10.0, -7.0, 3.0, ra_dc=0.2)
        read = compute_distortion(crossings, ug1_bias=-7.0, half_swing=3.0)
        assert {key: read[key] for key in ("ia_0", "ua_0", "pout_mw")} == pytest.approx(
            {key: by_hand[key] for key in ("ia_0", "ua_0", "pout_mw")}, rel=0.01)
        assert read["thd"] == pytest.approx(by_hand["thd"], abs=0.05)
        stage = compute_stage_params(crossings, line, ug1_bias=-7.0, points=points)
        assert (stage["gain"], stage["zout"]) == (
            pytest.approx(by_hand["gain"], rel=0.01), pytest.approx(by_hand["zout"], rel=0.01))

    def test_a_pentode_with_its_screen_on_the_anode(self) -> None:
        """An EL34 as a triode: the scan the device makes with the screen
        following the anode, against the model asked the same way. The load
        carries both currents, and the anode is spoken of by its own."""
        class Both:
            def ia(self, ua: float, ug1: float, _ug2: float = 0.0) -> float:
                return pentode.ia(ua, ug1, ua) + pentode.ig2(ua, ug1, ua)

        pentode = load_model("EL34")
        points = pentode.generate_scan(ScanGrid(
            ua=(0, 450, 10), ug1=(-35, 0, 1.5), ug2_track_ua=True, ug2_offset=0.0,
            uh=6.3, ih=1.5))
        assert all(p["ug2"] == p["ua"] for p in points)
        line = ResistiveLoadLine(ub=430, ra=3.5)
        read = compute_distortion(find_intersections(points, line), ug1_bias=-17.5,
                                  half_swing=12.0)
        by_hand = stage_of(Both(), 430.0, 3.5, -17.5, 12.0)
        assert 1.1 < load_per_anode(points) < 1.3
        assert read["ia_0"] * load_per_anode(points) == pytest.approx(by_hand["ia_0"], rel=0.01)
        assert read["ia_0"] == pytest.approx(
            pentode.ia(read["ua_0"], -17.5, read["ua_0"]), rel=0.03)
        assert read["pout_mw"] == pytest.approx(by_hand["pout_mw"], rel=0.01)
        assert read["thd"] == pytest.approx(by_hand["thd"], abs=0.5)

    def test_a_cathode_follower_gives_the_signal_back(self) -> None:
        model, points = quick_triode("12AU7")
        line = CathodeFollowerLoadLine(ub=250, rk=10.0, rl=47.0)
        crossings = find_intersections(points, line, ug1_bias=-8.0)
        stage = compute_stage_params(crossings, line, ug1_bias=-8.0, points=points)
        assert 0.8 < stage["gain"] < 1.0
        assert stage["zout"] < 1.0


class TestPointsOfSeveralSeries:

    def test_the_scan_before_what_is_laid_over_it(self) -> None:
        current = [dict(p, series_id=0) for p in quick_triode("12AX7")[1]]
        overlay = [dict(p, series_id=1) for p in quick_triode("12AU7")[1]]
        assert select_analysis_points(current + overlay) == current
        assert select_analysis_points(current + overlay, series_id=1) == overlay
        assert [s["series_id"] for s in get_available_series(
            current + overlay, {1: "12AU7 overlay"})] == [0, 1]


class TestTheEnds:

    @pytest.mark.parametrize("tube, ra", [("12AX7", 500.0), ("12AU7", 0.5)])
    def test_a_load_far_from_the_tube(self, tube: str, ra: float) -> None:
        """Half a megohm and half a kilohm: a figure all the same, and the
        rest point on the line."""
        model, points = quick_triode(tube)
        read = compute_distortion(find_intersections(points, ResistiveLoadLine(250, ra)))
        assert 0 < read["thd"] < 70
        assert read["ia_0"] == pytest.approx((250.0 - read["ua_0"]) / ra, rel=1e-3)

    def test_a_bias_by_the_outermost_level(self) -> None:
        """A bias one volt inside the outermost levels (2 V apart) leaves no
        level between it and the end of the widest swing: no figure; two
        levels farther in there is one."""
        _, points = quick_triode("12AU7")
        crossings = find_intersections(points, ResistiveLoadLine(ub=250, ra=10.0))
        assert compute_distortion(crossings, ug1_bias=-19.0) is None
        assert compute_distortion(crossings, ug1_bias=-1.0) is None
        assert compute_distortion(crossings, ug1_bias=-3.0) is not None

    def test_no_data_give_nothing(self) -> None:
        line = ResistiveLoadLine(ub=250, ra=10.0)
        assert find_intersections([], line) == []
        assert compute_distortion([]) is None
        assert compute_imd([]) is None
        assert compute_headroom([], ug1_bias=-5.0) is None
        assert sweep_amplitude([], line, ug1_bias=-5.0) == []
        assert sweep_ra([], ub=250) == []


def test_the_load_plot_keeps_to_the_screen_it_is_asked_at() -> None:
    """The level of the analysis, as if it alone had been measured."""
    points = load_model("EL84").generate_scan(PENTODE_PRESETS["EL84_multi_ug2"])
    asked = dict(ub=300, ra_min=2.0, ra_max=15.0, steps=4, ug1_bias=-7.0)
    rows = sweep_ra(points, ug2_filter=250.0, **asked)
    assert rows and rows == sweep_ra([p for p in points if p["ug2"] == 250.0], **asked)
    assert rows != sweep_ra(points, ug2_filter=200.0, **asked)
