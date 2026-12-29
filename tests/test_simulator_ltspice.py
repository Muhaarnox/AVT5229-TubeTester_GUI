"""The engine against LTspice, on scans from the virtual instrument.

The analysis panel and LTspice compute the same quantities from the
same fitted model by completely different routes: the engine solves the
circuit itself and extracts harmonics from its own samples, LTspice
runs a transient on a netlist and reports a Fourier table. Agreement
between them is the one check that neither side can fake alone.

The stages with transformer windings carry the most weight here. A
screen tap and a cathode winding tie the screen and the grid to the
anode; the engine does that inside its solve, in the tube's own
coordinates, while the netlist simply has the windings on the core and
lets the circuit work out the voltages and the currents -- two separate
implementations of one idea. At these operating points a tap drops the
distortion several times over and a cathode winding costs most of the
gain, so a netlist or an engine that ignored either would not quietly
disagree, it would fail by a factor.

Needs LTspice; skipped where it is absent.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import pytest


from tests._sim_rig import open_link, run_and_stamp, scan_settings
from lm19.amp_engine import AmplifierEngine, AmpParams
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    HD_METHOD_DFT,
)
from lm19.constants import (
    SOURCE_MEASUREMENTS,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    MODEL_TYPE_KOREN,
)
from lm19.ltspice_verify import (
    VerifyRequest,
    VerifyResult,
    ltspice_available,
    run_verification,
    stage_fields_from_analysis,
)
from lm19.scan.settings import ScanRange
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import FAST_SETTLE_SCALE, virtual_timebase
from lm19.tube_sim import fit_koren

pytest.importorskip("PySide6")

# A module fixture runs a scan, a fit and four LTspice batches before its
# first test; the ltspice mark gives every test here the time limit of a
# test that starts LTspice (tests/_ltspice_guard.py).
pytestmark = [
    pytest.mark.skipif(not ltspice_available(),
                       reason="LTspice is not installed here"),
    pytest.mark.ltspice,
]

# ── single-ended triode ──
TRIODE = "6N6P"
TRIODE_PA_MAX_W = 4.8
TRIODE_UA = ScanRange(start=40.0, stop=280.0, step=20.0)
TRIODE_UG1 = ScanRange(start=-14.0, stop=-2.0, step=2.0)
SE_UB, SE_RA_K, SE_BIAS, SE_SWING = 200.0, 5.0, -6.0, 3.0

# ── pentode stages with an output transformer ──
PENTODE = "EL84"
PENTODE_PA_MAX_W = 12.0
PENTODE_UA = ScanRange(start=50.0, stop=300.0, step=25.0)
PENTODE_UG1 = ScanRange(start=-14.0, stop=-4.0, step=2.0)
PENTODE_UG2 = ScanRange(start=200.0, stop=300.0, step=50.0)
STAGE_UB, STAGE_UG2 = 300.0, 300.0
SEPARATE_SCREEN_SUPPLY_V = 250.0
PP_RAA_K, PP_RA_DC_K, PP_BIAS = 8.0, 0.1, -10.0
XFMR_RA_K, XFMR_RA_DC_K, XFMR_BIAS = 5.2, 0.05, -7.0
UL_TAP = 0.43
CATHODE_WINDING = 0.1


@dataclass(frozen=True)
class Windings:
    """How screen and cathode are tied to the transformer, and the drive
    at which the stage is compared (a cathode winding takes most of the
    gain away, so it is driven harder)."""

    name: str
    screen_tap: float
    cathode_winding: float
    pp_swing: float
    xfmr_swing: float


PLAIN = Windings("plain", 0.0, 0.0, 8.0, 5.0)
ULTRALINEAR = Windings("ultralinear", UL_TAP, 0.0, 8.0, 5.0)
CATHODE = Windings("cathode_winding", 0.0, CATHODE_WINDING, 22.0, 14.0)
CATHODE_AND_TAP = Windings(
    "cathode_winding_and_tap", UL_TAP, CATHODE_WINDING, 22.0, 14.0)
WINDINGS: Tuple[Windings, ...] = (PLAIN, ULTRALINEAR, CATHODE, CATHODE_AND_TAP)

_SETTLE_S = 0.15
# Two independent routes to one number. The bands leave room for the
# difference between a sampled solve and a transient simulation, and are
# far narrower than any mistake worth catching: leaving a winding, its
# resistance or the screen current out moves these figures by 8 % and
# more.
_THD_REL = 0.05
_POUT_REL = 0.02
# ... down to a hundredth of a percent of distortion. Below that the
# simulator's own total moves with its tolerances: the pair with a
# cathode winding, a tap and a screen supply of its own reads 0.030 to
# 0.043 % between reltol 1e-6 and a doubled step count (its third and
# fifth harmonics stay put, the higher ones are its rounding), against
# 0.0391 % of the analysis solved to convergence.
_THD_FLOOR_PCT = 0.01
# Power is compared as FUNDAMENTAL against fundamental: the engine's
# peak-based figure is a different quantity and under compression reads
# some 10 % lower.
_POUT_KEY = "pout_fund_mw"
# The rest current of a single-ended transformer stage: the mean tube
# current of the run IS the rest current there (the feed keeps it).
_REST_REL = 0.002
# With a screen tap AND a cathode winding the netlist is the cruder of
# the two: its winding resistance carries the anode current alone,
# while the screen current also flows through the tapped part of the
# primary and through the cathode winding. Half a percent of the rest
# current.
_REST_REL_TAP_AND_CATHODE = 0.01
# Power of the cathode-winding stage at its drive, as a share of the
# plain pentode's at ITS drive (about a half at these operating points).
_CATHODE_POWER_SHARE = 0.6

Case = Tuple[Dict, VerifyResult]


def _scan(tube: str, ua, ug1, ug2=None, *, triode: bool,
          pa_max_w: float) -> List[Dict]:
    own = SimulatorSession()
    own.set_noise(False)
    with virtual_timebase(own, settle_scale=FAST_SETTLE_SCALE):
        link = open_link(own, tube, "L1")
        points = run_and_stamp(link, scan_settings(
            ua=ua, ug1=ug1, ug2=ug2, is_triode=triode,
            settle_s=_SETTLE_S, pa_max_w=pa_max_w,
        ))
    assert points, f"{tube}: the scan collected nothing"
    return points


def _netlist_text(verified: VerifyResult) -> str:
    netlists = sorted(Path(verified.workdir).glob("*.cir"))
    assert netlists, verified.workdir
    return "\n".join(path.read_text(encoding="utf-8", errors="replace")
                     for path in netlists)


def _elements(netlist: str) -> List[str]:
    """Names of the circuit elements of a netlist (first field of every
    line that is neither a comment nor a directive)."""
    return [line.split()[0] for line in netlist.splitlines()
            if line.strip() and line[0] not in "*."]


@pytest.fixture(scope="module")
def se_case(tmp_path_factory) -> Case:
    points = _scan(TRIODE, TRIODE_UA, TRIODE_UG1,
                   triode=True, pa_max_w=TRIODE_PA_MAX_W)
    fit = fit_koren(points, TOPOLOGY_TRIODE)
    engine = AmplifierEngine()
    engine.set_data(points, series_labels={}, srk=None, is_triode=True,
                    series_models={0: fit.model})
    result = engine.analyze(AmpParams(
        ub=SE_UB, ra=SE_RA_K, ug1_bias=SE_BIAS, half_swing=SE_SWING,
        circuit=CIRCUIT_SE, series_id=0, hd_method=HD_METHOD_DFT))
    source = next(iter(result.per_source.values()))
    assert source.dist is not None, source.dist_error

    verified = run_verification(
        VerifyRequest(circuit=CIRCUIT_SE, tube_type=TRIODE,
                      topology=TOPOLOGY_TRIODE, points=points, ub=SE_UB,
                      ra_kohm=SE_RA_K, ug1_bias=SE_BIAS,
                      half_swing=SE_SWING, model=fit.model),
        workdir=str(tmp_path_factory.mktemp("se_triode")))
    assert verified.runs, verified.warnings
    return source.dist, verified


@pytest.fixture(scope="module")
def pentode_stage():
    """(engine, points, fitted model) of the scanned pentode."""
    points = _scan(PENTODE, PENTODE_UA, PENTODE_UG1, PENTODE_UG2,
                   triode=False, pa_max_w=PENTODE_PA_MAX_W)
    fit = fit_koren(points, TOPOLOGY_PENTODE)
    engine = AmplifierEngine()
    engine.set_data(points, series_labels={}, srk=None, is_triode=False,
                    series_models={0: fit.model})
    return engine, points, fit.model


def _verify(pentode_stage, params: AmpParams, workdir: Path) -> VerifyResult:
    """LTspice run of the stage ``params`` describes. The request takes
    its load, winding resistance and windings through the same mapping
    the application uses."""
    _engine, points, model = pentode_stage
    verified = run_verification(
        VerifyRequest(circuit=params.circuit, tube_type=PENTODE,
                      topology=TOPOLOGY_PENTODE, points=points,
                      ub=params.ub, ug1_bias=params.ug1_bias,
                      half_swing=params.half_swing, ug2=params.ug2_filter,
                      model=model, **stage_fields_from_analysis(params)),
        workdir=str(workdir))
    assert verified.runs, (params, verified.warnings)
    return verified


def _pp_case(pentode_stage, w: Windings, screen_supply: float,
             workdir: Path) -> Case:
    engine = pentode_stage[0]
    params = AmpParams(
        ub=STAGE_UB, ug1_bias=PP_BIAS, half_swing=w.pp_swing,
        circuit=CIRCUIT_PP, pp_raa=PP_RAA_K, pp_ra_dc=PP_RA_DC_K,
        ug2_filter=screen_supply, hd_method=HD_METHOD_DFT, series_id=0,
        sources=[SOURCE_MEASUREMENTS],
        ul_tap=w.screen_tap or None,
        cathode_winding=w.cathode_winding or None)
    result = engine.analyze(params)
    assert result.pp_dist is not None, (w.name, result.pp_dist_error)
    return result.pp_dist, _verify(pentode_stage, params, workdir)


@pytest.fixture(scope="module")
def pp_cases(pentode_stage, tmp_path_factory) -> Dict[str, Case]:
    """Push-pull: engine and LTspice for every winding arrangement."""
    return {
        w.name: _pp_case(pentode_stage, w, STAGE_UG2,
                         tmp_path_factory.mktemp(f"pp_{w.name}"))
        for w in WINDINGS
    }


@pytest.fixture(scope="module")
def pp_separate_screen_supply(pentode_stage, tmp_path_factory) -> Case:
    """Both windings, the screen winding returned to a supply of its own
    below the anode supply."""
    return _pp_case(pentode_stage, CATHODE_AND_TAP, SEPARATE_SCREEN_SUPPLY_V,
                    tmp_path_factory.mktemp("pp_separate_screen_supply"))


@pytest.fixture(scope="module")
def xfmr_cases(pentode_stage, tmp_path_factory) -> Dict[str, Case]:
    """Single-ended transformer stage, the same winding arrangements."""
    engine, _points, model = pentode_stage
    out: Dict[str, Case] = {}
    for w in WINDINGS:
        params = AmpParams(
            ub=STAGE_UB, ug1_bias=XFMR_BIAS, half_swing=w.xfmr_swing,
            circuit=CIRCUIT_SE_XFMR, ra=XFMR_RA_K, ra_dc=XFMR_RA_DC_K,
            ug2_filter=STAGE_UG2, hd_method=HD_METHOD_DFT, series_id=0,
            sources=[model.model_type],
            ul_tap=w.screen_tap or None,
            cathode_winding=w.cathode_winding or None)
        result = engine.analyze(params)
        source = next(iter(result.per_source.values()))
        assert source.dist is not None, (w.name, source.dist_error)
        out[w.name] = (source.dist, _verify(
            pentode_stage, params, tmp_path_factory.mktemp(f"xf_{w.name}")))
    return out


def _assert_agree(case: Case) -> None:
    dist, verified = case
    run = verified.runs[0]
    assert run.thd_pct == pytest.approx(
        dist["thd"], rel=_THD_REL, abs=_THD_FLOOR_PCT), (
            dist["thd"], run.thd_pct)
    assert run.pout_fund_mw == pytest.approx(dist[_POUT_KEY], rel=_POUT_REL), (
        dist[_POUT_KEY], run.pout_fund_mw)
    assert 0.0 < dist["thd"] < 70.0 and dist[_POUT_KEY] > 0.0


class TestSingleEndedTriode:
    def test_the_distortion_agrees(self, se_case):
        dist, verified = se_case
        assert verified.runs[0].thd_pct == pytest.approx(
            dist["thd"], rel=_THD_REL), (dist["thd"],
                                         verified.runs[0].thd_pct)

    def test_the_power_agrees(self, se_case):
        dist, verified = se_case
        assert verified.runs[0].pout_fund_mw == pytest.approx(
            dist[_POUT_KEY], rel=_POUT_REL)

    def test_the_result_says_what_was_simulated(self, se_case):
        """Method visibility: the basis of the figure travels with it."""
        _, verified = se_case
        assert verified.basis.strip()
        assert MODEL_TYPE_KOREN in verified.basis.lower()


class TestPushPull:
    """Distortion and power of the pair, engine against LTspice."""

    @pytest.mark.parametrize("windings", WINDINGS, ids=lambda w: w.name)
    def test_engine_and_ltspice_agree(self, pp_cases, windings: Windings):
        _assert_agree(pp_cases[windings.name])

    def test_the_tap_changes_what_ltspice_simulates(self, pp_cases):
        """Discriminates a netlist that drops the tap and runs pentode.

        Both sides have to move together: LTspice with the tap must be
        far from LTspice without it, and close to the engine with it.
        """
        fixed_dist, fixed_run = pp_cases[PLAIN.name]
        ul_dist, ul_run = pp_cases[ULTRALINEAR.name]
        assert ul_run.runs[0].thd_pct < fixed_run.runs[0].thd_pct / 2.0, (
            fixed_run.runs[0].thd_pct, ul_run.runs[0].thd_pct)
        assert ul_dist["thd"] < fixed_dist["thd"] / 2.0

    def test_the_cathode_winding_changes_what_ltspice_simulates(
        self, pp_cases,
    ):
        """A cathode winding costs gain: at almost three times the drive
        of the plain pentode the stage delivers clearly less power. A
        netlist or an engine without the winding would deliver several
        times MORE at that drive."""
        plain_dist, plain_run = pp_cases[PLAIN.name]
        cfb_dist, cfb_run = pp_cases[CATHODE.name]
        assert CATHODE.pp_swing > 2.5 * PLAIN.pp_swing
        assert (cfb_run.runs[0].pout_fund_mw
                < _CATHODE_POWER_SHARE * plain_run.runs[0].pout_fund_mw)
        assert cfb_dist[_POUT_KEY] < _CATHODE_POWER_SHARE * plain_dist[_POUT_KEY]
        assert cfb_run.runs[0].thd_pct < plain_run.runs[0].thd_pct / 5.0
        assert cfb_dist["thd"] < plain_dist["thd"] / 5.0

    def test_screen_winding_on_a_supply_of_its_own(
        self, pp_cases, pp_separate_screen_supply,
    ):
        """The windings carry no voltage where the anode sits at ITS
        supply; the screen then rests on the screen supply. A stage model
        pivoted on the wrong one of the two voltages idles the screen
        somewhere between them and disagrees with the circuit."""
        _assert_agree(pp_separate_screen_supply)
        dist, _verified = pp_separate_screen_supply
        common_dist, _ = pp_cases[CATHODE_AND_TAP.name]
        # and the lower screen supply is a different stage altogether
        assert dist["iq_per_tube"] < 0.7 * common_dist["iq_per_tube"]

    def test_the_windings_are_in_the_netlist(self, pp_cases):
        """Cheap structural twin of the pins above: a winding of the
        stage is an inductor on the transformer core, one per valve."""
        expected = {
            PLAIN.name: set(),
            ULTRALINEAR.name: {"Lsa", "Lsb"},
            CATHODE.name: {"Lka", "Lkb"},
            CATHODE_AND_TAP.name: {"Lsa", "Lsb", "Lka", "Lkb"},
        }
        assert set(expected) == {w.name for w in WINDINGS}
        for name, windings in expected.items():
            netlist = _netlist_text(pp_cases[name][1])
            elements = _elements(netlist)
            extra = {e for e in elements if e.startswith(("Ls", "Lk"))}
            assert extra == windings, name
            coupling = [line.split() for line in netlist.splitlines()
                        if line.startswith("K1 ")]
            assert len(coupling) == 1
            assert set(coupling[0][1:-1]) == {"L1", "L2"} | windings, name

    def test_the_winding_resistance_is_in_the_netlist(self, pp_cases):
        """Each half of the primary brings its DC resistance: with a
        cathode winding the rest point depends on it."""
        for name, (_dist, verified) in pp_cases.items():
            elements = _elements(_netlist_text(verified))
            assert {"Rdca", "Rdcb"} <= set(elements), name


class TestSingleEndedTransformer:
    """The same winding arrangements around one valve."""

    @pytest.mark.parametrize("windings", WINDINGS, ids=lambda w: w.name)
    def test_engine_and_ltspice_agree(self, xfmr_cases, windings: Windings):
        _assert_agree(xfmr_cases[windings.name])

    @pytest.mark.parametrize("windings", WINDINGS, ids=lambda w: w.name)
    def test_the_tube_rests_where_the_circuit_puts_it(
        self, xfmr_cases, windings: Windings,
    ):
        """The winding resistance sets the rest point and nothing else,
        and a cathode winding has its share of it: the current of the
        tube is where that shows, not the distortion (a cathode winding
        without resistance moves it by 0.4 %, the distortion by less
        than the simulator can tell). The run is under signal, so what
        it averages is the mean current under signal — the rest current
        shifted by what the curved characteristic rectifies."""
        dist, verified = xfmr_cases[windings.name]
        band = (_REST_REL_TAP_AND_CATHODE
                if windings.screen_tap and windings.cathode_winding
                else _REST_REL)
        assert verified.runs[0].ia_avg_ma == pytest.approx(
            dist["ia_mean"], rel=band), windings.name
        assert dist["ia_0"] > 50.0
        # within what the signal rectifies
        assert dist["ia_mean"] == pytest.approx(dist["ia_0"], rel=0.02)

    def test_the_windings_change_what_ltspice_simulates(self, xfmr_cases):
        plain_dist, plain_run = xfmr_cases[PLAIN.name]
        for arrangement in (ULTRALINEAR, CATHODE):
            dist, run = xfmr_cases[arrangement.name]
            assert run.runs[0].thd_pct < plain_run.runs[0].thd_pct / 3.0, (
                arrangement.name, run.runs[0].thd_pct)
            assert dist["thd"] < plain_dist["thd"] / 3.0, arrangement.name

    def test_the_windings_are_in_the_netlist(self, xfmr_cases):
        expected = {
            PLAIN.name: set(),
            ULTRALINEAR.name: {"Ls"},
            CATHODE.name: {"Lk"},
            CATHODE_AND_TAP.name: {"Ls", "Lk"},
        }
        assert set(expected) == {w.name for w in WINDINGS}
        for name, windings in expected.items():
            netlist = _netlist_text(xfmr_cases[name][1])
            elements = _elements(netlist)
            extra = {e for e in elements if e.startswith(("Ls", "Lk"))}
            assert extra == windings, name
            assert "Rdc" in elements, name
