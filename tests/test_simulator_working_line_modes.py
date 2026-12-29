"""The working line in every tube mode and every circuit.

A tube reaches the analysis in one of three modes -- a true triode, a
pentode with its own screen supply, and a pentode strapped as a triode
-- and each of those can be loaded four ways. The line drawn for each
combination has to be the line of THAT circuit, not of the one whose
data happened to be loaded last, so all twelve are measured on the
virtual instrument and checked against the circuit equation:

    resistive      Ia = (Ub - Ua) / Ra
    follower       Ia = (Ub - Ua) / (Rk + Rl)        -- load in the cathode
    transformer    AC line through Q, slope 1/Ra, reaching ABOVE Ub
    push-pull      both tubes solved together on their curves: between
                   Zaa/2 (both conduct) and Zaa/4 (partner cut off)

The circuit list comes from the registry, so a fifth circuit fails
here until it is measured too.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pytest


from tests._sim_rig import open_link, run_and_stamp, scan_settings
from lm19.amp_engine import (
    PP_LINE_CURVES,
    AmplifierEngine,
    AmpParams,
)
from lm19.amplifier.distortion import load_per_anode
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    CIRCUITS,
    SWING_HOLD_TOLERANCE_V,
)
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.scan.settings import ScanRange
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import FAST_SETTLE_SCALE, virtual_timebase

pytest.importorskip("PySide6")

# Circuit values. The follower and the push-pull take theirs from the
# defaults of AmpParams, so they are named once here and asserted
# against the drawn line rather than re-entered.
CF_RK_K = AmpParams.cf_rk
CF_RL_K = AmpParams.cf_rl
PP_RAA_K = AmpParams.pp_raa
# Winding resistance the anode is fed through: the quiescent anode
# voltage is the supply less the drop on it, not the supply itself.
PP_RA_DC_K = AmpParams.pp_ra_dc
XFMR_RA_DC_K = AmpParams.ra_dc

HALF_SWING = 2.0
_SETTLE_S = 0.15
_TOL_MA = 0.05
_TOL_V = 0.5
_SLOPE_REL = 0.02
# Both ends of the swing and the rest point, whatever levels were read
# between them. (The tester reads a level a few hundredths off the one told.)
_PP_VERTICES = 3
# Impedance seen per tube: half the anode-to-anode load while the
# partner still conducts, a quarter of it once it does not.
_PP_CLASS_A_DIVISOR = 2.0
_PP_CLASS_B_DIVISOR = 4.0


@dataclass(frozen=True)
class Mode:
    """One tube mode: how it was measured and how it is then loaded.

    The supply is chosen so the operating point falls INSIDE the
    measured region. Outside it there is nothing to draw a line
    through -- a 6N6P biased at -6 V and held at 250 V would be asked
    to dissipate twelve watts on a five-watt anode.
    """
    topology: str
    tube: str
    ua: ScanRange
    ug1: ScanRange
    ug2: Optional[ScanRange]
    track: bool
    pa_max_w: float
    ub: float
    ra: float
    bias: float
    ug2_filter: Optional[float] = None
    # (over 10 kΩ a tube of forty milliamperes rests in the knee of its curves)
    bias_of_a_follower: Optional[float] = None

    @property
    def is_triode(self) -> bool:
        return self.topology == TOPOLOGY_TRIODE


MODES: Tuple[Mode, ...] = (
    Mode(topology=TOPOLOGY_TRIODE, tube="6N6P",
         ua=ScanRange(start=40.0, stop=280.0, step=20.0),
         ug1=ScanRange(start=-14.0, stop=-2.0, step=2.0),
         ug2=None, track=False, pa_max_w=4.8,
         ub=120.0, ra=4.0, bias=-8.0),
    Mode(topology=TOPOLOGY_PENTODE, tube="EL84",
         ua=ScanRange(start=50.0, stop=250.0, step=25.0),
         ug1=ScanRange(start=-12.0, stop=-4.0, step=2.0),
         ug2=ScanRange(start=200.0, stop=250.0, step=50.0),
         track=False, pa_max_w=12.0,
         ub=200.0, ra=4.0, bias=-8.0, ug2_filter=250.0, bias_of_a_follower=-10.0),
    Mode(topology=TOPOLOGY_TRIODE_CONNECTED, tube="EL84",
         ua=ScanRange(start=50.0, stop=250.0, step=25.0),
         ug1=ScanRange(start=-14.0, stop=-4.0, step=2.0),
         ug2=ScanRange(start=0.0, stop=0.0, step=1.0),
         track=True, pa_max_w=12.0,
         ub=200.0, ra=4.0, bias=-8.0),
)
MODES_BY_NAME = {mode.topology: mode for mode in MODES}


@pytest.fixture(scope="module")
def measured() -> Dict[str, Tuple[List[Dict], AmplifierEngine]]:
    """One scan per tube mode, each with an engine over its points."""
    out: Dict[str, Tuple[List[Dict], AmplifierEngine]] = {}
    own = SimulatorSession()
    own.set_noise(False)
    with virtual_timebase(own, settle_scale=FAST_SETTLE_SCALE):
        for mode in MODES:
            link = open_link(own, mode.tube, "L1")
            extra: Dict = {"pa_max_w": mode.pa_max_w}
            if mode.track:
                extra["ug2_track_ua"] = True
                extra["ug2_offset"] = 0.0
            points = run_and_stamp(link, scan_settings(
                ua=mode.ua, ug1=mode.ug1, ug2=mode.ug2,
                is_triode=mode.is_triode, settle_s=_SETTLE_S, **extra,
            ))
            assert points, f"{mode.topology} measured nothing"
            engine = AmplifierEngine()
            engine.set_data(points, series_labels={}, srk=None,
                            is_triode=mode.is_triode)
            out[mode.topology] = (points, engine)
    return out


def _view(measured, topology: str, circuit: str):
    mode = MODES_BY_NAME[topology]
    _, engine = measured[topology]
    bias = mode.bias_of_a_follower if circuit == CIRCUIT_CF else None
    return engine.compute_working_line(AmpParams(
        ub=mode.ub, ra=mode.ra, ug1_bias=mode.bias if bias is None else bias,
        half_swing=HALF_SWING, series_id=0, circuit=circuit,
        ug2_filter=mode.ug2_filter,
    ))


def _of_the_load(measured, topology: str) -> float:
    """What the load carries for a milliampere of the line on the plot, which
    is that of the anode: with the screen on the anode, its current too."""
    points, _ = measured[topology]
    per_anode = load_per_anode(points)
    assert (per_anode > 1.05) is (topology == TOPOLOGY_TRIODE_CONNECTED)
    return per_anode


def _slope_per_kohm(polyline, first: int, second: int) -> float:
    """-dIa/dUa between two vertices, i.e. 1/R in mA per volt."""
    (ua1, ia1), (ua2, ia2) = polyline[first], polyline[second]
    return (ia1 - ia2) / (ua2 - ua1)


ALL_CASES = [(mode.topology, circuit)
             for mode in MODES for circuit in sorted(CIRCUITS)]


class TestTheMatrixIsComplete:
    def test_every_circuit_in_the_registry_is_measured(self):
        covered = {circuit for _, circuit in ALL_CASES}
        assert covered == set(CIRCUITS), set(CIRCUITS) ^ covered

    def test_every_tube_mode_is_measured(self):
        assert {mode.topology for mode in MODES} == {
            TOPOLOGY_TRIODE, TOPOLOGY_PENTODE, TOPOLOGY_TRIODE_CONNECTED}

    def test_the_scans_are_what_each_mode_claims(self, measured):
        """A mode whose data is not in that mode would pin nothing."""
        triode, _ = measured[TOPOLOGY_TRIODE]
        assert all(p.get("ug2", 0.0) == 0.0 for p in triode)

        pentode, _ = measured[TOPOLOGY_PENTODE]
        levels = {round(p["ug2"], -1) for p in pentode}
        assert len(levels) >= 2, levels

        strapped, _ = measured[TOPOLOGY_TRIODE_CONNECTED]
        assert all(abs(p["ug2"] - p["ua"]) < 2.0 for p in strapped), \
            "the screen does not follow the anode"


class TestEveryCombinationDrawsItsLine:
    @pytest.mark.parametrize("topology,circuit", ALL_CASES)
    def test_a_line_is_produced(self, measured, topology, circuit):
        view = _view(measured, topology, circuit)
        assert view.error is None, (topology, circuit, view.error)
        assert len(view.polyline) >= 2, (topology, circuit)

    @pytest.mark.parametrize("topology", [m.topology for m in MODES])
    def test_the_resistive_line_is_the_resistor(self, measured, topology):
        mode = MODES_BY_NAME[topology]
        view = _view(measured, topology, CIRCUIT_SE)
        ends = sorted(view.polyline)
        assert ends[0] == pytest.approx(
            (0.0, mode.ub / mode.ra / _of_the_load(measured, topology)), abs=_TOL_MA)
        assert ends[-1] == pytest.approx((mode.ub, 0.0), abs=_TOL_V)

    @pytest.mark.parametrize("topology", [m.topology for m in MODES])
    def test_the_follower_loads_the_cathode(self, measured, topology):
        """The cathode resistor sets the rest point; the signal sees it
        in parallel with the load, which hangs on a capacitor."""
        mode = MODES_BY_NAME[topology]
        view = _view(measured, topology, CIRCUIT_CF)
        per_anode = _of_the_load(measured, topology)
        assert view.q_ia * per_anode == pytest.approx(
            (mode.ub - view.q_ua) / CF_RK_K, abs=_TOL_MA)
        signal_load = per_anode * CF_RK_K * CF_RL_K / (CF_RK_K + CF_RL_K)
        assert _slope_per_kohm(view.polyline, 0, -1) == pytest.approx(
            1.0 / signal_load, rel=1e-6)
        ends = sorted(view.polyline)
        assert ends[-1] == pytest.approx(
            (view.q_ua + view.q_ia * signal_load, 0.0), abs=_TOL_V)

    @pytest.mark.parametrize("topology", [m.topology for m in MODES])
    def test_the_transformer_swings_above_the_supply(self, measured,
                                                     topology):
        """The defining property: no DC drop, so the anode goes past Ub
        — from the point of the mean current of the signal, as far as that
        current takes it through the load."""
        mode = MODES_BY_NAME[topology]
        view = _view(measured, topology, CIRCUIT_SE_XFMR)
        assert view.q_ua is not None and view.q_ia is not None
        reach = max(ua for ua, _ in view.polyline)
        assert reach > mode.ub, (reach, mode.ub)
        mean = view.hd or {"ua_mean": view.q_ua, "ia_mean": view.q_ia}
        assert reach == pytest.approx(
            mean["ua_mean"]
            + mean["ia_mean"] * _of_the_load(measured, topology) * mode.ra, rel=1e-3)

    @pytest.mark.parametrize("topology", [m.topology for m in MODES])
    def test_the_transformer_anode_sits_below_the_supply(self, measured,
                                                         topology):
        """By the drop on the winding it is fed through, exactly."""
        mode = MODES_BY_NAME[topology]
        view = _view(measured, topology, CIRCUIT_SE_XFMR)
        assert view.q_ua == pytest.approx(
            mode.ub - view.q_ia * XFMR_RA_DC_K, abs=_TOL_V), (
            view.q_ua, mode.ub, view.q_ia)


class TestThePushPullLineIsThePairOnItsCurves:
    """Without a model the line of a pair is the path the two tubes take
    when they are solved together on the measured curves: at every level
    the two anode currents differ by what the voltage of half the
    primary puts through a quarter of the anode-to-anode load."""

    @staticmethod
    def _solved(view) -> Dict[float, Dict]:
        """The pair at every measured level it was solved at."""
        return {round(c["ug1"], 2): c for c in view.pp_composite}

    @pytest.mark.parametrize("topology", [m.topology for m in MODES])
    def test_it_is_the_joint_solve_and_says_so(self, measured, topology):
        view = _view(measured, topology, CIRCUIT_PP)
        assert view.pp_line_source == PP_LINE_CURVES
        path = view.pp_trajectory
        assert [(p["ua"], p["ia"]) for p in path] == [tuple(v) for v in view.polyline]
        bias = MODES_BY_NAME[topology].bias
        on_the_path = [p["ug1"] for p in path]
        assert len(path) >= _PP_VERTICES and bias in on_the_path
        assert (on_the_path[0], on_the_path[-1]) == pytest.approx(
            (bias - HALF_SWING, bias + HALF_SWING))
        solved = self._solved(view)
        at_a_level = [p for p in path if round(p["ug1"], 2) in solved]
        assert at_a_level
        for point in at_a_level:
            level = solved[round(point["ug1"], 2)]
            assert (point["ua"], point["ia"]) == pytest.approx(
                (level["ua_a"], level["ia_a"]), abs=_TOL_MA)

    @pytest.mark.parametrize("topology", [m.topology for m in MODES])
    def test_every_marker_balances_the_transformer(self, measured,
                                                   topology):
        mode = MODES_BY_NAME[topology]
        view = _view(measured, topology, CIRCUIT_PP)
        solved = self._solved(view)
        # one at every level of the swing: those at its ends too, which the
        # tester reads a little beside
        assert [marker["ug1"] for marker in view.intersections] == sorted(
            {p["ug1"] for p in measured[topology][0]
             if abs(p["ug1"] - mode.bias) <= HALF_SWING + SWING_HOLD_TOLERANCE_V})
        for marker in view.intersections:
            pair = solved[round(marker["ug1"], 2)]
            half_primary = view.q_ua - marker["ua"]
            assert (pair["ia_a"] - pair["ia_b"]) * _of_the_load(
                measured, topology) == pytest.approx(
                    half_primary / (PP_RAA_K / _PP_CLASS_B_DIVISOR), abs=_TOL_MA), marker

    @pytest.mark.parametrize("topology", [m.topology for m in MODES])
    def test_the_working_tube_sees_between_a_quarter_and_a_half(
            self, measured, topology):
        """Driven up, a tube works on half the load while its partner
        still conducts and on a quarter of it once the partner is cut
        off — never outside the two."""
        view = _view(measured, topology, CIRCUIT_PP)
        upper = sorted((ua, ia) for ua, ia in view.polyline
                       if ia >= view.q_ia - _TOL_MA)
        assert len(upper) >= 2, upper
        slope = _slope_per_kohm(upper, 0, len(upper) - 1) * _of_the_load(measured, topology)
        assert (1.0 - _SLOPE_REL) / (PP_RAA_K / _PP_CLASS_A_DIVISOR) <= slope
        assert slope <= (1.0 + _SLOPE_REL) / (PP_RAA_K / _PP_CLASS_B_DIVISOR)

    @pytest.mark.parametrize("topology", [m.topology for m in MODES])
    def test_it_passes_through_the_rest_point(self, measured, topology):
        mode = MODES_BY_NAME[topology]
        view = _view(measured, topology, CIRCUIT_PP)
        (at_bias,) = (p for p in view.pp_trajectory if p["ug1"] == mode.bias)
        assert (at_bias["ua"], at_bias["ia"]) == (view.q_ua, view.q_ia)
        # ... between the levels read on either side of it
        solved = self._solved(view).values()
        below = max((c for c in solved if c["ug1"] <= mode.bias), key=lambda c: c["ug1"])
        above = min((c for c in solved if c["ug1"] > mode.bias), key=lambda c: c["ug1"])
        assert below["ia_a"] <= view.q_ia <= above["ia_a"]
        assert above["ua_a"] <= view.q_ua <= below["ua_a"]
        # A transformer-coupled anode sits at the supply LESS the drop
        # on the winding it is fed through -- a line that ignored the
        # winding would put it exactly at Ub.
        assert view.q_ua == pytest.approx(
            mode.ub - view.q_ia * PP_RA_DC_K, abs=_TOL_V), (
            view.q_ua, mode.ub, view.q_ia)
