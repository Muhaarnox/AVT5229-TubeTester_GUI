"""LTspice verification of the amplifier analysis.

Offline pins: the netlist builder for all 4 circuits (engine
idealization: fixed bias, ideal choke/transformer), the .four table
parser (authentic LTspice 26 format), IMD from a synthetic two-tone
(exact physics: attenuated sidebands are recovered), average current
from .raw, worker stop plumbing.

Integration (@requires_ltspice, real LTspice): SE and PP EL84 —
physical ranges; PP also discriminates coupled half-winding polarity
(a K sign error zeroes Pout); cancel returns a partial result.
"""

import math
from pathlib import Path

import numpy as np
import pytest
from packaging.requirements import Requirement

import lm19.ltspice_verify as ltspice_verify
from lm19.amp_engine import AmpParams
from lm19.ltspice_raw import LTSPICE_EXE
from lm19.ltspice_verify import (
    IMD_F1_HZ,
    IMD_F2_HZ,
    LtspiceVerifyError,
    VERIFY_WARN_CANCELLED,
    VerifyRequest,
    VerifyTube,
    build_verify_netlist,
    imd_from_signal,
    parse_four_table,
    read_ltspice_log,
    run_verification,
    stage_fields_from_analysis,
    subckt_name_of,
    tube_current_avg_ma,
)
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    CIRCUITS,
)
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
)
from lm19.tube_model_base import (
    MODEL_TYPE_KOREN,
)

requires_ltspice = pytest.mark.skipif(
    not Path(LTSPICE_EXE).exists(),
    reason=f"LTspice not found at {LTSPICE_EXE}",
)

_NL_ARGS = dict(sub_path="C:/tmp/m.sub", sub_name="EL84", ub=300.0,
                ra_ohm=5600.0, bias_v=-11.0, amp_v=9.0, ug2_v=300.0)
# The longest simulation the module runs: the two-tone one.
_LONGEST_RUN_S = ((ltspice_verify._IMD_SETTLE_CYCLES_F1
                   + ltspice_verify._IMD_MEASURE_CYCLES_F1) / IMD_F1_HZ)


def test_the_numpy_asked_for_has_what_a_run_is_read_with():
    """``np.trapezoid`` came with numpy 2.0: on an older one the check failed
    after LTspice had done its work."""
    asked = Path(__file__).resolve().parents[1] / "requirements.txt"
    numpy = next(needed for needed in map(
        Requirement, asked.read_text(encoding="utf-8").split()) if needed.name == "numpy")
    assert numpy.specifier.contains("2.0.0") and not numpy.specifier.contains("1.26.4")


class TestNetlistBuilder:
    def test_se_pentode(self):
        n = build_verify_netlist(CIRCUIT_SE, pentode=True, **_NL_ARGS)
        assert '.include "C:/tmp/m.sub"' in n
        assert "Ra ub out 5600" in n
        assert "XU out g 0 g2 EL84" in n          # pin order A G K G2
        assert "SINE(-11 9 1000)" in n            # bias/amp/f0 in right slots
        assert "Vg2 g2 0 300" in n
        assert ".four 1000 9 5 V(out)" in n
        assert ".tran 0 0.015 0.01 2e-06" in n

    def test_se_triode_has_no_screen(self):
        n = build_verify_netlist(CIRCUIT_SE, pentode=False, **_NL_ARGS)
        assert "XU out g 0 EL84" in n             # triode pin order A G K
        assert "Vg2" not in n and "g2" not in n

    def test_cf_screen_rides_on_cathode(self):
        n = build_verify_netlist(CIRCUIT_CF, pentode=True, cf_rk_ohm=1500.0,
                                 cf_rl_ohm=4000.0, **_NL_ARGS)
        assert "XU ub g out g2 EL84" in n         # anode to supply
        assert "Vg2 g2 out 300" in n              # Vg2k constant, NOT g2-0

    def test_cf_loads_rest_and_signal_separately(self):
        """The cathode resistor carries the rest current; the external
        load hangs on a capacitor and is not the resistor of the
        request's signal load."""
        n = build_verify_netlist(CIRCUIT_CF, pentode=False, cf_rk_ohm=1500.0,
                                 cf_rl_ohm=4000.0, **_NL_ARGS)
        assert "Rk out 0 1500" in n
        assert "Rl outl 0 4000" in n
        assert "Cl out outl" in n
        assert "5600" not in n                    # the signal load itself

    def test_cf_without_an_external_load(self):
        n = build_verify_netlist(CIRCUIT_CF, pentode=False, cf_rk_ohm=1500.0,
                                 **_NL_ARGS)
        assert "Rk out 0 1500" in n
        assert "Rl outl" not in n and "Cl out" not in n

    def test_cf_grid_is_biased_against_the_resting_cathode(self):
        """The bias of a follower is grid to cathode: its grid source
        stands on the cathode's rest voltage, held for the run, not on
        ground."""
        n = build_verify_netlist(CIRCUIT_CF, pentode=False, cf_rk_ohm=1500.0,
                                 **_NL_ARGS)
        assert "Rhold out gref 1e+07" in n
        assert "Chold gref 0 1e-05" in n          # 100 s with the resistor
        assert "Vgg g gref SINE(-11 9 1000)" in n
        assert "Vgg g 0 " not in n

    def test_cf_two_tone_stands_on_the_same_reference(self):
        tt = {"f1": 60.0, "a1": 4.0, "f2": 7000.0, "a2": 1.0}
        n = build_verify_netlist(CIRCUIT_CF, pentode=False, cf_rk_ohm=1500.0,
                                 two_tone=tt, **_NL_ARGS)
        assert "Vg1g g gm SINE(-11 4 60)" in n
        assert "Vg2g gm gref SINE(0 1 7000)" in n

    def test_cf_needs_its_cathode_resistor(self):
        with pytest.raises(LtspiceVerifyError, match="cathode resistor"):
            build_verify_netlist(CIRCUIT_CF, pentode=False, **_NL_ARGS)

    def test_the_other_stages_keep_the_grid_on_ground(self):
        for circuit in (CIRCUIT_SE, CIRCUIT_SE_XFMR):
            n = build_verify_netlist(circuit, pentode=False, **_NL_ARGS)
            assert "Vgg g 0 SINE(-11 9 1000)" in n and "gref" not in n

    def test_pp_coupled_halves_and_antiphase(self):
        n = build_verify_netlist(CIRCUIT_PP, pentode=True, **_NL_ARGS)
        assert "K1 L1 L2 1" in n
        assert "Rl a1 a2 5600" in n               # Ra_aa across full primary
        assert "XA a1 ga 0 g2a EL84" in n
        assert "XB a2 gb 0 g2b EL84" in n
        assert "Vg2a g2a 0 300" in n and "Vg2b g2b 0 300" in n
        assert "SINE(-11 9 1000 0 0 180)" in n    # tube B in anti-phase
        assert "Eout out 0 a1 a2 1" in n

    @staticmethod
    def _element(netlist: str, name: str) -> list:
        """Fields of the netlist line that defines element ``name``."""
        rows = [ln.split() for ln in netlist.splitlines()
                if ln.split() and ln.split()[0] == name]
        assert len(rows) == 1, (name, rows)
        return rows[0]

    def test_screen_tap_is_a_winding_on_its_own_anode_half(self):
        """A screen tap is a REAL winding returned to the screen supply,
        so its current reaches the load through the core — a voltage
        source following the anode would hide that current. In push-pull
        each screen winding must follow ITS OWN anode half (a crossed
        pair is the plausible wiring bug): the halves are dotted at
        opposite ends, hence the two screen windings in opposite order."""
        n = build_verify_netlist(CIRCUIT_PP, pentode=True, ul_tap=0.43,
                                 **_NL_ARGS)
        assert "Vg2a sg2a 0 300" in n and "Vg2b sg2b 0 300" in n
        lsa, lsb = self._element(n, "Lsa"), self._element(n, "Lsb")
        assert lsa[1:3] == ["g2a", "sg2a"]        # dotted at the screen
        assert lsb[1:3] == ["sg2b", "g2b"]        # dotted at the supply
        half_primary = float(self._element(n, "L1")[3])
        for winding in (lsa, lsb):
            assert float(winding[3]) == pytest.approx(
                0.43 ** 2 * half_primary, rel=1e-5)
        assert "K1 L1 L2 Lsa Lsb 1" in n
        assert "Bg2" not in n                     # no behavioural source

    def test_negative_tap_reverses_the_screen_winding(self):
        n = build_verify_netlist(CIRCUIT_PP, pentode=True, ul_tap=-0.43,
                                 **_NL_ARGS)
        assert self._element(n, "Lsa")[1:3] == ["sg2a", "g2a"]
        assert self._element(n, "Lsb")[1:3] == ["g2b", "sg2b"]

    def test_cathode_winding_lifts_the_cathode_off_ground(self):
        """Each cathode goes to the live end of its own winding, phased
        against its anode half; the screens stay on their supply."""
        n = build_verify_netlist(CIRCUIT_PP, pentode=True,
                                 cathode_winding=0.1, **_NL_ARGS)
        lka, lkb = self._element(n, "Lka"), self._element(n, "Lkb")
        assert lka[1:3] == ["0", "ka"]
        assert lkb[1:3] == ["kb", "0"]
        half_primary = float(self._element(n, "L1")[3])
        for winding in (lka, lkb):
            assert float(winding[3]) == pytest.approx(
                0.1 ** 2 * half_primary, rel=1e-5)
        assert "XA a1 ga ka g2a EL84" in n
        assert "XB a2 gb kb g2b EL84" in n
        assert "Vg2a g2a 0 300" in n and "Vg2b g2b 0 300" in n
        assert "K1 L1 L2 Lka Lkb 1" in n

    def test_single_ended_transformer_windings_share_the_feed_choke(self):
        n = build_verify_netlist(CIRCUIT_SE_XFMR, pentode=True, ul_tap=0.4,
                                 cathode_winding=0.1, **_NL_ARGS)
        assert self._element(n, "Lk")[1:3] == ["k", "0"]
        assert self._element(n, "Ls")[1:3] == ["sg2", "g2"]
        assert "XU a g k g2 EL84" in n
        assert "K1 Lfeed Lk Ls 1" in n
        plain = build_verify_netlist(CIRCUIT_SE_XFMR, pentode=True,
                                     **_NL_ARGS)
        assert "K1" not in plain and "XU a g 0 g2 EL84" in plain

    def test_ul_tap_zero_keeps_fixed_screen(self):
        n = build_verify_netlist(CIRCUIT_SE, pentode=True, ul_tap=0.0, **_NL_ARGS)
        assert "Vg2 g2 0 300" in n and "Bg2" not in n

    @pytest.mark.parametrize("circuit", (CIRCUIT_SE, CIRCUIT_CF))
    @pytest.mark.parametrize("windings", (
        {"ul_tap": 0.43}, {"cathode_winding": 0.1}))
    def test_windings_refused_without_a_transformer(self, circuit, windings):
        with pytest.raises(LtspiceVerifyError, match="output transformer"):
            build_verify_netlist(circuit, pentode=True, **windings,
                                 **_NL_ARGS)

    def test_cathode_winding_in_the_wrong_sense_refused(self):
        with pytest.raises(LtspiceVerifyError, match=">= 0"):
            build_verify_netlist(CIRCUIT_PP, pentode=True,
                                 cathode_winding=-0.1, **_NL_ARGS)

    # ── DC resistance of the windings ──

    def test_winding_resistance_sits_in_the_supply_lead(self):
        """Single-ended: the resistance feeds the choke, a capacitor
        across it holds the rest-point drop for the whole run."""
        n = build_verify_netlist(CIRCUIT_SE_XFMR, pentode=True,
                                 ra_dc_ohm=50.0, **_NL_ARGS)
        assert self._element(n, "Rdc")[1:] == ["ub", "c", "50"]
        assert self._element(n, "Cdc")[1:3] == ["ub", "c"]
        assert self._element(n, "Lfeed")[1:3] == ["c", "a"]
        # no other winding: nobody to hand the drop on to
        assert [e for e in self._elements(n) if e.startswith("E")] == ["Eout"]
        assert "Vg2 g2 0 300" in n

    def test_a_transformer_stage_works_through_its_winding(self):
        """The load across the winding, nothing in the way of a direct
        current, and the wave read against the feed."""
        n = build_verify_netlist(CIRCUIT_SE_XFMR, pentode=True, **_NL_ARGS)
        assert self._element(n, "Lfeed")[1:3] == self._element(n, "Rl")[1:3] == ["ub", "a"]
        assert self._element(n, "Eout")[1:] == ["out", "0", "a", "ub", "1"]
        assert not [name for name in self._elements(n) if name.startswith("Cc")]

    @pytest.mark.parametrize("two_tone", [None, {"f1": 60.0, "f2": 7000.0, "a1": 4.0, "a2": 1.0}])
    def test_a_stage_that_rectifies_has_the_time_to_come_to_its_mean(self, two_tone):
        """The winding, the capacitor across its resistance and that of a
        follower: a few of their time constants pass before a cycle is
        measured, and in one of them the winding is still no load."""
        slow_hz = 60.0 if two_tone else 1000.0
        n = build_verify_netlist(CIRCUIT_SE_XFMR, pentode=True, ra_dc_ohm=50.0, two_tone=two_tone, **_NL_ARGS)
        follower = build_verify_netlist(CIRCUIT_CF, pentode=False, cf_rk_ohm=5600.0, cf_rl_ohm=5600.0,
                                        two_tone=two_tone, **_NL_ARGS)
        load = float(self._element(n, "Rl")[3])
        for netlist, settles_s in ((n, float(self._element(n, "Lfeed")[3]) / load),
                                   (n, 50.0 * float(self._element(n, "Cdc")[3])),
                                   (follower, 5600.0 * float(self._element(follower, "Cl")[3]))):
            waits_s = float(next(line for line in netlist.splitlines() if line.startswith(".tran")).split()[3])
            assert waits_s > 5.0 * settles_s
            assert 2.0 * math.pi * slow_hz * settles_s > 10.0

    def test_a_pair_holds_its_rest_state_for_the_longest_run(self):
        """Its primary carries no net direct current of the signal: with a
        time constant near the run length it drifts with the even harmonics."""
        pair = build_verify_netlist(CIRCUIT_PP, pentode=False, ra_dc_ohm=50.0, **_NL_ARGS)
        assert (float(self._element(pair, "L1")[3]) / _NL_ARGS["ra_ohm"]
                > 50.0 * _LONGEST_RUN_S)
        assert 50.0 * float(self._element(pair, "Cdca")[3]) > 100.0 * _LONGEST_RUN_S

    def test_windings_carry_their_share_of_the_drop(self):
        """Push-pull, both windings: each cathode is lifted by its share
        of the drop of ITS OWN half, each screen supply lowered by the
        tap's share of the same drop."""
        n = build_verify_netlist(CIRCUIT_PP, pentode=True, ul_tap=0.43,
                                 cathode_winding=0.1, ra_dc_ohm=120.0,
                                 **_NL_ARGS)
        assert self._element(n, "Rdca")[1:] == ["ub", "ca", "120"]
        assert self._element(n, "Rdcb")[1:] == ["ub", "cb", "120"]
        assert self._element(n, "L1")[1:3] == ["a1", "ca"]
        assert self._element(n, "L2")[1:3] == ["cb", "a2"]
        # cathode: + gamma * (supply - feed node), under the winding
        assert self._element(n, "Eka")[1:] == ["kca", "0", "ub", "ca", "0.1"]
        assert self._element(n, "Ekb")[1:] == ["kcb", "0", "ub", "cb", "0.1"]
        assert self._element(n, "Lka")[1:3] == ["kca", "ka"]
        assert self._element(n, "Lkb")[1:3] == ["kb", "kcb"]
        # screen: supply + tap * (feed node - supply), under its source
        assert self._element(n, "Vg2a")[1:] == ["sg2a", "mg2a", "300"]
        assert self._element(n, "Vg2b")[1:] == ["sg2b", "mg2b", "300"]
        assert self._element(n, "Eg2a")[1:] == ["mg2a", "0", "ca", "ub", "0.43"]
        assert self._element(n, "Eg2b")[1:] == ["mg2b", "0", "cb", "ub", "0.43"]

    def test_reversed_screen_winding_reverses_its_share_of_the_drop(self):
        n = build_verify_netlist(CIRCUIT_SE_XFMR, pentode=True, ul_tap=-0.3,
                                 ra_dc_ohm=50.0, **_NL_ARGS)
        assert self._element(n, "Eg2")[1:] == ["mg2", "0", "c", "ub", "-0.3"]

    @pytest.mark.parametrize("circuit", (CIRCUIT_SE_XFMR, CIRCUIT_PP))
    def test_no_winding_resistance_no_extra_elements(self, circuit):
        windings = dict(ul_tap=0.43, cathode_winding=0.1)
        plain = build_verify_netlist(circuit, pentode=True, **windings,
                                     **_NL_ARGS)
        assert build_verify_netlist(circuit, pentode=True, ra_dc_ohm=0.0,
                                    **windings, **_NL_ARGS) == plain
        assert [e for e in self._elements(plain) if e.startswith(("Rdc", "Cdc", "E"))] == ["Eout"]

    @pytest.mark.parametrize("circuit", (CIRCUIT_SE, CIRCUIT_CF))
    def test_winding_resistance_refused_without_a_transformer(self, circuit):
        with pytest.raises(LtspiceVerifyError, match="output transformer"):
            build_verify_netlist(circuit, pentode=True, ra_dc_ohm=50.0,
                                 **_NL_ARGS)

    def test_negative_winding_resistance_refused(self):
        with pytest.raises(LtspiceVerifyError, match=">= 0"):
            build_verify_netlist(CIRCUIT_PP, pentode=True, ra_dc_ohm=-1.0,
                                 **_NL_ARGS)

    @staticmethod
    def _elements(netlist: str) -> list:
        """Names of all circuit elements of a netlist."""
        return [ln.split()[0] for ln in netlist.splitlines()
                if ln.strip() and ln[0] not in "*."]


class TestStageFieldsFromAnalysis:
    """The analysis keeps one set of load fields per circuit; a request
    built from the wrong set simulates another stage."""

    @staticmethod
    def _params(circuit, **overrides) -> AmpParams:
        # no two loads and no two resistances are equal
        fields = dict(circuit=circuit, ra=5.2, ra_dc=0.07, pp_raa=8.0,
                      pp_ra_dc=0.15, cf_rk=1.5, cf_rl=4.0, ul_tap=0.4,
                      cathode_winding=0.1)
        fields.update(overrides)
        return AmpParams(**fields)

    _NO_SCREEN_FEED = {"screen_resistor_kohm": 0.0, "screen_supply": 0.0,
                       "screen_bypass": False}
    _NO_FOLLOWER = {"cf_rk_kohm": 0.0, "cf_rl_kohm": 0.0, **_NO_SCREEN_FEED}

    def test_push_pull_reads_the_pair_fields(self):
        assert stage_fields_from_analysis(self._params(CIRCUIT_PP)) == {
            "ra_kohm": 8.0, "ra_dc_kohm": 0.15,
            "ul_tap": 0.4, "cathode_winding": 0.1, **self._NO_FOLLOWER}

    def test_single_ended_transformer_reads_its_own_fields(self):
        assert stage_fields_from_analysis(self._params(CIRCUIT_SE_XFMR)) == {
            "ra_kohm": 5.2, "ra_dc_kohm": 0.07,
            "ul_tap": 0.4, "cathode_winding": 0.1, **self._NO_FOLLOWER}

    def test_resistive_stage_has_no_windings(self):
        assert stage_fields_from_analysis(self._params(CIRCUIT_SE)) == {
            "ra_kohm": 5.2, "ra_dc_kohm": 0.0,
            "ul_tap": 0.0, "cathode_winding": 0.0, **self._NO_FOLLOWER}

    def test_cathode_follower_reads_its_two_loads(self):
        """Not the anode load of the other circuits: the cathode
        resistor, the external load, and for the power what the signal
        sees — the two in parallel."""
        fields = stage_fields_from_analysis(self._params(CIRCUIT_CF))
        assert fields == {
            "ra_kohm": pytest.approx(1.5 * 4.0 / 5.5), "ra_dc_kohm": 0.0,
            "ul_tap": 0.0, "cathode_winding": 0.0,
            "cf_rk_kohm": 1.5, "cf_rl_kohm": 4.0, **self._NO_SCREEN_FEED}
        unloaded = stage_fields_from_analysis(
            self._params(CIRCUIT_CF, cf_rl=0.0))
        assert unloaded["ra_kohm"] == 1.5 and unloaded["cf_rl_kohm"] == 0.0

    def test_every_circuit_is_mapped(self):
        """Each circuit of the registry has a test above."""
        assert CIRCUITS == {CIRCUIT_PP, CIRCUIT_SE_XFMR, CIRCUIT_SE,
                            CIRCUIT_CF}

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_unset_windings_are_zero(self, circuit):
        fields = stage_fields_from_analysis(self._params(
            circuit, ul_tap=None, cathode_winding=None))
        assert fields["ul_tap"] == 0.0 and fields["cathode_winding"] == 0.0

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_netlist_accepts_what_the_mapping_produces(self, circuit):
        """The mapping never asks the netlist for something it refuses,
        and every field of it reaches the request."""
        fields = stage_fields_from_analysis(self._params(circuit))
        request = VerifyRequest(circuit=circuit, tube_type="EL84",
                                topology=TOPOLOGY_PENTODE, points=[],
                                **fields)
        netlist = build_verify_netlist(
            request.circuit, pentode=True, sub_path="m.sub",
            sub_name="EL84", ub=request.ub,
            ra_ohm=request.ra_kohm * 1000.0, bias_v=request.ug1_bias,
            amp_v=request.half_swing, ug2_v=300.0, ul_tap=request.ul_tap,
            cathode_winding=request.cathode_winding,
            ra_dc_ohm=request.ra_dc_kohm * 1000.0,
            cf_rk_ohm=request.cf_rk_kohm * 1000.0,
            cf_rl_ohm=request.cf_rl_kohm * 1000.0)
        assert netlist.rstrip().endswith(".end")

    def test_two_tone_replaces_four_directive(self):
        tt = {"f1": 60.0, "a1": 4.0, "f2": 7000.0, "a2": 1.0}
        n = build_verify_netlist(CIRCUIT_SE, pentode=False, two_tone=tt, **_NL_ARGS)
        assert ".four" not in n
        assert "SINE(-11 4 60)" in n
        assert "SINE(0 1 7000)" in n

    def test_pentode_without_ug2_refused(self):
        args = dict(_NL_ARGS, ug2_v=None)
        with pytest.raises(LtspiceVerifyError, match="Ug2"):
            build_verify_netlist(CIRCUIT_SE, pentode=True, **args)

    def test_unknown_circuit_refused(self):
        with pytest.raises(LtspiceVerifyError, match="unknown circuit"):
            build_verify_netlist("otl", pentode=False, **_NL_ARGS)


# Authentic LTspice 26 log block (live run, EL84 SE @ ±9 V).
_FOUR_BLOCK = (
    "Fourier components of V(out)\nN-Period=4\nDC component:138.198\n\n"
    "Harmonic\tFrequency\t Fourier \tNormalized\t Phase  \tNormalized\n"
    " Number \t  [Hz]   \tComponent\t Component\t[degree]\tPhase [deg]\n"
    "    1   \t 1.000e+03\t 1.485e+02\t 1.000e+00\t  -89.99\t    0.00\n"
    "    2   \t 2.000e+03\t 2.047e+01\t 1.379e-01\t -179.96\t  -89.97\n"
    "    3   \t 3.000e+03\t 1.659e+01\t 1.118e-01\t  -89.97\t    0.02\n"
    "    9   \t 9.000e+03\t 2.000e-01\t 1.347e-03\t  -89.80\t    0.19\n"
    "Partial Harmonic Distortion: 18.149194%\n"
    "Total Harmonic Distortion:   18.149307%\n"
)


class TestFourParser:
    def test_authentic_block(self):
        out = parse_four_table(_FOUR_BLOCK)
        assert out["fund_v"] == pytest.approx(148.5)
        assert out["hd_pct"][2] == pytest.approx(13.79)
        assert out["hd_pct"][3] == pytest.approx(11.18)
        assert out["hd_pct"][9] == pytest.approx(0.1347)

    def test_the_distortion_is_that_of_the_harmonics_of_the_table(self):
        """... as the engine counts it, not the total the log prints."""
        assert parse_four_table(_FOUR_BLOCK)["thd_pct"] == pytest.approx(
            (13.79 ** 2 + 11.18 ** 2 + 0.1347 ** 2) ** 0.5)

    def test_missing_table_raises(self):
        with pytest.raises(LtspiceVerifyError, match="Fourier"):
            parse_four_table("simulation aborted\n")


class TestSubcktName:
    def test_reads_actual_name(self, tmp_path):
        p = tmp_path / "verify_model.sub"
        p.write_text("* comment\n.SUBCKT EL84 A G K G2\n.ENDS\n")
        assert subckt_name_of(p) == "EL84"   # NOT the file stem

    def test_missing_subckt_raises(self, tmp_path):
        p = tmp_path / "empty.sub"
        p.write_text("* nothing here\n")
        with pytest.raises(LtspiceVerifyError, match="SUBCKT"):
            subckt_name_of(p)


class TestLogEncoding:
    def test_utf16_log(self, tmp_path):
        p = tmp_path / "a.log"
        p.write_bytes("Total: ok".encode("utf-16-le"))
        assert "Total" in read_ltspice_log(p)

    def test_cp1252_log(self, tmp_path):
        p = tmp_path / "b.log"
        p.write_bytes(b"Total Harmonic Distortion: 1.5%")
        assert "1.5%" in read_ltspice_log(p)


class TestImdFromSignal:
    def test_recovers_planted_sidebands(self):
        """Physically honest synthetic: carrier at f2 with distinct 2nd/3rd
        order sidebands; the analyzer must read back the planted ratios."""
        f1, f2 = IMD_F1_HZ, IMD_F2_HZ
        a2, s2, s3 = 10.0, 0.25, 0.1         # IMD2=5%, IMD3=2% — asymmetric
        t = np.linspace(0.0, 8 / f1, 240_000)
        v = (a2 * np.sin(2 * np.pi * f2 * t)
             + s2 * np.sin(2 * np.pi * (f2 - f1) * t)
             + s2 * np.sin(2 * np.pi * (f2 + f1) * t)
             + s3 * np.sin(2 * np.pi * (f2 - 2 * f1) * t)
             + s3 * np.sin(2 * np.pi * (f2 + 2 * f1) * t))
        imd = imd_from_signal(t, v)
        assert imd["imd2"] == pytest.approx(5.0, rel=0.02)
        assert imd["imd3"] == pytest.approx(2.0, rel=0.02)

    def test_window_too_short_raises(self):
        t = np.linspace(0.0, 0.5 / IMD_F1_HZ, 1000)
        with pytest.raises(LtspiceVerifyError, match="2 low-tone"):
            imd_from_signal(t, np.sin(t))


class TestTubeCurrentAvg:
    def test_time_weighted_average(self):
        # non-uniform grid: plain mean would give a different answer
        t = np.array([0.0, 1.0, 3.0])
        ia = np.array([0.0, 0.010, 0.010])
        raw = {"variables": ["time", "Ix(xu:A)"],
               "data": np.column_stack([t, ia])}
        # trapezoid: (0.005*1 + 0.010*2)/3 = 0.008(3) A → 8.33 mA
        assert tube_current_avg_ma(raw) == pytest.approx(8.3333, rel=1e-3)

    def test_the_tube_asked_for(self):
        """A pair of two has two currents: the first was told for both."""
        raw = {"variables": ["time", "Ix(xa:A)", "Ix(xb:A)"],
               "data": np.array([[0.0, 0.010, 0.013], [1.0, 0.010, 0.013]])}
        assert tube_current_avg_ma(raw) == pytest.approx(10.0)
        assert tube_current_avg_ma(raw, "A") == pytest.approx(10.0)
        assert tube_current_avg_ma(raw, "B") == pytest.approx(13.0)
        assert tube_current_avg_ma(raw, "U") is None

    def test_no_tube_variable_returns_none(self):
        raw = {"variables": ["time", "V(out)"],
               "data": np.zeros((3, 2))}
        assert tube_current_avg_ma(raw) is None


class TestLtspiceExeOverride:
    def test_configured_exe_checked_instead_of_default(self, tmp_path):
        from lm19.ltspice_verify import ltspice_available
        missing = tmp_path / "nope" / "LTspice.exe"
        assert ltspice_available(str(missing)) is False
        present = tmp_path / "MyLTspice.exe"
        present.write_bytes(b"MZ")
        assert ltspice_available(str(present)) is True

    def test_run_verification_reports_configured_path(self, tmp_path):
        req = VerifyRequest(circuit=CIRCUIT_SE, tube_type="X", topology=TOPOLOGY_TRIODE,
                            points=[])
        with pytest.raises(LtspiceVerifyError,
                           match=r"nope[/\\]LTspice\.exe"):
            run_verification(req, workdir=str(tmp_path),
                             ltspice_exe=str(tmp_path / "nope"
                                             / "LTspice.exe"))


class TestResolveVerifyWorkdir:
    def test_empty_config_uses_system_temp(self, tmp_path, monkeypatch):
        from lm19.ltspice_verify import resolve_verify_workdir
        system, anchor = tmp_path / "system", tmp_path / "application"
        system.mkdir()
        monkeypatch.setattr("tempfile.tempdir", str(system))    # (nothing is left in that of the user)
        wd = resolve_verify_workdir("", anchor)
        assert wd.exists() and wd.name.startswith("lm19_verify_") and wd.parent == system

    def test_relative_config_resolves_against_anchor(self, tmp_path):
        from lm19.ltspice_verify import resolve_verify_workdir
        wd = resolve_verify_workdir("ltspice_runs", tmp_path)
        assert wd.parent == tmp_path / "ltspice_runs"
        assert wd.name.startswith("verify_")

    def test_absolute_config_used_as_is_with_collision_suffix(
            self, tmp_path):
        from lm19.ltspice_verify import resolve_verify_workdir
        first = resolve_verify_workdir(str(tmp_path), tmp_path / "other")
        first.mkdir()
        second = resolve_verify_workdir(str(tmp_path), tmp_path / "other")
        assert first.parent == tmp_path and second.parent == tmp_path
        assert first != second              # same-second collision suffixed


class TestWorkerPlumbing:
    def test_stop_flag_reaches_run_verification(self, monkeypatch):
        from app.workers import AmpVerifyWorker
        import lm19.ltspice_verify as lv

        captured = {}

        def fake_run(req, *, workdir, ltspice_exe=None, stop=None,
                     progress=None):
            captured["stop"] = stop
            return lv.VerifyResult()

        monkeypatch.setattr(lv, "run_verification", fake_run)
        req = VerifyRequest(circuit=CIRCUIT_SE, tube_type="X", topology=TOPOLOGY_TRIODE,
                            points=[])
        worker = AmpVerifyWorker(req, "C:/tmp")
        emitted = []
        worker.finished_result.connect(lambda r: emitted.append(r))
        worker._execute()
        assert emitted, "finished_result not emitted"
        assert captured["stop"]() is False
        worker.stop()
        assert captured["stop"]() is True   # live view of _stop_requested


# ----------------------------------------------------------------------
# Integration — real LTspice runs
# ----------------------------------------------------------------------


@pytest.mark.ltspice
@requires_ltspice
@pytest.mark.timeout(300)
class TestLiveVerification:
    @pytest.fixture(scope="class")
    def el84_points(self):
        from lm19.tube_sim import quick_pentode
        _, pts = quick_pentode("EL84")
        return pts

    def test_se_el84_physical_ranges(self, el84_points, tmp_path):
        req = VerifyRequest(
            circuit=CIRCUIT_SE, tube_type="EL84", topology=TOPOLOGY_PENTODE,
            points=el84_points, model_type=MODEL_TYPE_KOREN, ub=300.0, ra_kohm=5.6,
            ug1_bias=-11.0, half_swing=5.0, ug2=300.0)
        vr = run_verification(req, workdir=str(tmp_path / CIRCUIT_SE))
        run = vr.runs[0]
        assert 3.0 < run.thd_pct < 40.0
        assert 200.0 < run.pout_fund_mw < 6000.0
        assert run.ia_avg_ma is not None and 5.0 < run.ia_avg_ma < 80.0
        assert run.hd_pct[2] > 0.5      # SE: strong 2nd harmonic
        assert vr.fit_rms_ma is not None
        # bulky waveforms deleted after parsing; text artifacts kept
        wd = Path(vr.workdir)
        assert not list(wd.glob("*.raw")), "parsed .raw files must be deleted"
        assert list(wd.glob("*.cir")) and list(wd.glob("*.log"))
        # relocatable for manual re-runs: bare-filename include, not absolute
        cir_text = next(wd.glob("*.cir")).read_text(encoding="ascii")
        assert '.include "verify_model.sub"' in cir_text

    def test_pp_el84_matches_datasheet_scale(self, el84_points, tmp_path):
        """PP EL84 300V/8k/−11V/±9V: P1 ≈ 17–18 W @ THD ≈ 9–10% (engine
        reference 17.6 W @ 9.7). A wrong coupling polarity of the primary
        halves collapses Pout to ~0 — this pin discriminates it."""
        req = VerifyRequest(
            circuit=CIRCUIT_PP, tube_type="EL84", topology=TOPOLOGY_PENTODE,
            points=el84_points, model_type=MODEL_TYPE_KOREN, ub=300.0, ra_kohm=8.0,
            ug1_bias=-11.0, half_swing=9.0, ug2=300.0)
        vr = run_verification(req, workdir=str(tmp_path / CIRCUIT_PP))
        run = vr.runs[0]
        assert 14_000.0 < run.pout_fund_mw < 21_000.0
        assert 6.0 < run.thd_pct < 13.0
        assert run.hd_pct[2] < 1.0      # matched pair: even harmonics cancel

    def test_pp_ul43_matches_reference(self, el84_points, tmp_path):
        """UL 43% tap, same OP: project reference (DFT engine)
        is P1 ≈ 7.8 W @ THD ≈ 2.1% — far below the pentode connection.
        A screen NOT following its anode reproduces pentode numbers."""
        req = VerifyRequest(
            circuit=CIRCUIT_PP, tube_type="EL84", topology=TOPOLOGY_PENTODE,
            points=el84_points, model_type=MODEL_TYPE_KOREN, ub=300.0, ra_kohm=8.0,
            ug1_bias=-11.0, half_swing=9.0, ug2=300.0, ul_tap=0.43)
        vr = run_verification(req, workdir=str(tmp_path / "ul"))
        run = vr.runs[0]
        assert 5_500.0 < run.pout_fund_mw < 11_000.0
        assert run.thd_pct < 5.0

    def test_pp_of_two_tubes_simulates_both(self, el84_points, tmp_path):
        """The second tube draws 1.3 times the current of the first at every
        voltage: each rests at its own current, and the even harmonics of the
        two no longer cancel. Two copies of the first leave none of them."""
        stage = dict(circuit=CIRCUIT_PP, tube_type="EL84", topology=TOPOLOGY_PENTODE,
                     points=el84_points, ub=250.0, ra_kohm=8.0, ug1_bias=-9.0,
                     half_swing=6.0, ug2=250.0)
        second = VerifyTube("EL84", TOPOLOGY_PENTODE, [
            dict(p, ia=1.3 * p["ia"], ig2=1.3 * p["ig2"]) for p in el84_points])
        of_two = run_verification(VerifyRequest(**stage, tube_b=second),
                                  workdir=str(tmp_path / "two")).stage_run
        copies = run_verification(VerifyRequest(**stage),
                                  workdir=str(tmp_path / "copies")).stage_run
        assert of_two.ia_avg_b_ma == pytest.approx(1.3 * of_two.ia_avg_ma, rel=0.05)
        assert copies.hd_pct[2] < 0.05 < 0.3 < of_two.hd_pct[2]
        assert of_two.pout_fund_mw > 1.05 * copies.pout_fund_mw

    def test_cancel_returns_partial_with_warning(self, el84_points,
                                                 tmp_path):
        req = VerifyRequest(
            circuit=CIRCUIT_SE, tube_type="EL84", topology=TOPOLOGY_PENTODE,
            points=el84_points, model_type=MODEL_TYPE_KOREN, ub=300.0, ra_kohm=5.6,
            ug1_bias=-11.0, half_swing=5.0, ug2=300.0)
        vr = run_verification(req, workdir=str(tmp_path / "cancel"),
                              stop=lambda: True)
        assert vr.runs == [] and vr.stage_run is None
        assert vr.warnings == [{"code": VERIFY_WARN_CANCELLED}]
