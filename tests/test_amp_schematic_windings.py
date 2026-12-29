"""Amplifier schematics exported for LTspice: what they connect, and the
windings of the output transformer in them.

A schematic is text until a simulator reads it, so the claims here are
checked on both sides: the generated text (values, nets, which template)
and what LTspice itself makes of it — its netlist must leave no pin
unconnected, and in a transient run the windings must act the way the
stage model says: the cathode rises when the anode falls, by the turns
ratio; the screen follows its own anode.

A transformer stage is written with the operating point of the analysis
(bias and drive on the grid source, the cathode straight on its return),
so the exported schematic is the analysed stage: the last classes run it
in LTspice and compare the output power with the engine's. The same
holds for a resistor in series with the screen and for a cathode
follower, whose bias is a grid-to-cathode voltage.
"""

from __future__ import annotations

import math
import re
import subprocess
import types
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

import app.export_manager as export_manager
import app.plots_export as plots_export
from app.stage_of_the_panel import StageOfThePanel
from lm19.amp_engine import AmpParams, AmplifierEngine
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    CIRCUITS,
    HD_METHOD_DFT,
)
from lm19.amplifier.stage_params import (
    SCREEN_RESISTOR_CIRCUITS,
    TRANSFORMER_CIRCUITS,
)
from lm19.constants import (
    MODEL_TYPE_KOREN,
    SOURCE_MEASUREMENTS,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
)
from lm19.ltspice_asc import AmpSchematicParams, generate_amp_schematic
from lm19.ltspice_raw import LTSPICE_EXE, get_variable, parse_raw
from lm19.spice_export import fit_and_export_spice
from lm19.tube_sim import quick_pentode, quick_triode
from tests._main_window import exports_of
from tests._spice_rig import SpiceExport

requires_ltspice = pytest.mark.skipif(
    not Path(LTSPICE_EXE).exists(),
    reason=f"LTspice not found at {LTSPICE_EXE}",
)

# ── the stage every schematic here is generated for ──
UB = 250.0
RA_OHM = 5000.0
RAA_OHM = 8000.0
RA_DC_OHM = 40.0
R_LOAD_OHM = 8.0
F_LOW_HZ = 20.0
SCREEN_TAP = 0.43
GAMMA = 0.1
TOPOLOGIES = (TOPOLOGY_TRIODE, TOPOLOGY_PENTODE)
TUBE_OF = {TOPOLOGY_TRIODE: "12AU7", TOPOLOGY_PENTODE: "EL84"}
LTSPICE_TIMEOUT_S = 60
# Coupling of the windings in the transformer templates: leakage of a
# good output transformer, a tenth of a percent of the primary.
COUPLING = "0.9995"
# The windings of the templates leak a little and carry their DC
# resistance, so a winding delivers its turns ratio to about a percent.
# A wrong phase flips the sign, a squared ratio is ten times off.
TURNS_REL = 0.03
# A resistor in series with the screen, and the time constant the
# capacitor across it is sized for.
SCREEN_OHM = 22000.0
SCREEN_HOLD_S = 10.0
# Nets the templates name themselves, besides ground.
OWN_NETS = {
    (CIRCUIT_PP, TOPOLOGY_PENTODE): {"out", "sg"},
    (CIRCUIT_PP, TOPOLOGY_TRIODE): {"out"},
    (CIRCUIT_SE, TOPOLOGY_PENTODE): {"sg"},
    (CIRCUIT_SE_XFMR, TOPOLOGY_PENTODE): {"sg"},
    (CIRCUIT_CF, TOPOLOGY_TRIODE): {"k", "gref", "out"},
    (CIRCUIT_CF, TOPOLOGY_PENTODE): {"k", "gref", "out"},
}


def _points(topology: str) -> List[Dict]:
    quick = quick_pentode if topology == TOPOLOGY_PENTODE else quick_triode
    return quick(TUBE_OF[topology])[1]


def _generate(folder: Path, topology: str, circuit: str,
              **windings: float) -> Path:
    """The schematic of one stage next to a stub model file."""
    folder.mkdir(parents=True, exist_ok=True)
    sub = folder / f"{TUBE_OF[topology]}.sub"
    sub.write_text("* stub\n", encoding="utf-8")
    asc = generate_amp_schematic(
        str(sub), TUBE_OF[topology], _points(topology), topology, AmpSchematicParams(
            circuit=circuit, ub=UB, ra_ohm=f"{RA_OHM:g}", ra_aa_ohm=f"{RAA_OHM:g}",
            ra_dc_ohm=f"{RA_DC_OHM:g}", pp_ra_dc_ohm=f"{RA_DC_OHM:g}",
            r_load=f"{R_LOAD_OHM:g}", f_low=F_LOW_HZ, **windings))
    assert asc is not None
    return Path(asc)


def _text(folder: Path, topology: str, circuit: str,
          **windings: float) -> str:
    return _generate(folder, topology, circuit, **windings).read_text(
        encoding="utf-8")


def _symbols(content: str) -> Dict[str, Dict[str, str]]:
    """Every named component of a schematic: its symbol line and
    attributes."""
    found: Dict[str, Dict[str, str]] = {}
    current: Dict[str, str] = {}
    for line in content.splitlines():
        if line.startswith("SYMBOL "):
            current = {"SYMBOL": line[len("SYMBOL "):]}
        elif line.startswith("SYMATTR "):
            key, _, value = line[len("SYMATTR "):].partition(" ")
            current[key] = value
            if key == "InstName":
                found[value] = current
    return found


def _nets(content: str) -> Dict[Tuple[int, int], str]:
    return {(int(x), int(y)): net for x, y, net in re.findall(
        r"^FLAG (-?\d+) (-?\d+) (\S+)$", content, flags=re.MULTILINE)}


def _winding_ends(content: str, name: str) -> Tuple[str, str]:
    """Nets at the dotted and at the far end of a generated winding."""
    kind, x, y, rotation = _symbols(content)[name]["SYMBOL"].split()
    assert (kind, rotation) == ("ind", "R0")
    nets = _nets(content)
    return (nets[(int(x) + 16, int(y) + 16)],
            nets[(int(x) + 16, int(y) + 96)])


def _henry(content: str, name: str) -> float:
    value = _symbols(content)[name]["Value"]
    return float(value[:-1]) * 1e-3 if value.endswith("m") else float(value)


def _rser(content: str, name: str) -> float:
    return float(_symbols(content)[name]["SpiceLine"].split("=")[1])


def _coupled(content: str) -> List[str]:
    line = re.search(r"!K1 (.+)$", content, flags=re.MULTILINE)
    assert line is not None
    return line.group(1).split()


L_PRIMARY = RA_OHM / (2.0 * math.pi * F_LOW_HZ)
L_PAIR_HALF = RAA_OHM / (2.0 * math.pi * F_LOW_HZ) / 4.0


class TestPlainStage:
    """No windings asked for: the schematic of the template."""

    @pytest.mark.parametrize("topology", TOPOLOGIES)
    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_nothing_is_left_to_fill_in(
        self, tmp_path, topology: str, circuit: str,
    ) -> None:
        content = _text(tmp_path, topology, circuit)
        assert re.findall(r"\{[a-z_0-9]+\}", content) == []
        assert not {"Lk", "Ls", "Lka", "Lkb", "Lsa", "Lsb"} & set(
            _symbols(content))
        # nothing but ground, and the nets the template names itself
        named = set(_nets(content).values()) - {"0"}
        assert named == OWN_NETS.get((circuit, topology), set())
        assert not {"Rg2", "Rg2a", "Rg2b", "Cg2", "Cg2a", "Cg2b"} & set(
            _symbols(content))

    @pytest.mark.parametrize("topology", TOPOLOGIES)
    def test_single_ended_transformer_couples_two_windings(
        self, tmp_path, topology: str,
    ) -> None:
        content = _text(tmp_path, topology, CIRCUIT_SE_XFMR)
        assert _coupled(content) == ["L1", "L2", COUPLING]
        assert _henry(content, "L1") == pytest.approx(L_PRIMARY, rel=2e-3)

    @pytest.mark.parametrize("topology", TOPOLOGIES)
    def test_a_pair_is_on_its_transformer_with_or_without_windings(
        self, tmp_path, topology: str,
    ) -> None:
        content = _text(tmp_path, topology, CIRCUIT_PP)
        names = set(_symbols(content))
        assert {"La", "Lb", "L2", "Rload"} <= names
        assert not {"Ra1", "Ra2"} & names
        assert _coupled(content) == ["La", "Lb", "L2", COUPLING]
        for half in ("La", "Lb"):
            assert _henry(content, half) == pytest.approx(
                L_PAIR_HALF, rel=1e-5)
        assert ".tran" in content and ".dc" not in content

    @pytest.mark.parametrize("topology", TOPOLOGIES)
    @pytest.mark.parametrize("circuit", sorted(TRANSFORMER_CIRCUITS))
    def test_a_transformer_stage_has_no_cathode_resistor(
        self, tmp_path, topology: str, circuit: str,
    ) -> None:
        names = set(_symbols(_text(tmp_path, topology, circuit)))
        assert not {"Rk", "Rk1", "Rk2"} & names

    @pytest.mark.parametrize("topology", TOPOLOGIES)
    def test_the_resistive_stage_keeps_its_cathode_resistor(
        self, tmp_path, topology: str,
    ) -> None:
        content = _text(tmp_path, topology, CIRCUIT_SE, ug1_bias=-3.0,
                        half_swing=1.5)
        assert _symbols(content)["Rk"]["Value"] == "1.5k"
        # the bias of the panel is not for its source: the resistor makes it
        assert content == _text(tmp_path / "again", topology, CIRCUIT_SE, half_swing=1.5)
        assert _symbols(content)["V2"]["Value"] == "SINE(0 1.5 1k)"
        assert ".dc V2" in content

    @pytest.mark.parametrize("topology", TOPOLOGIES)
    @pytest.mark.parametrize("circuit", sorted(CIRCUITS - TRANSFORMER_CIRCUITS))
    def test_a_stage_without_a_transformer_has_nothing_to_wind_on(
        self, tmp_path, topology: str, circuit: str,
    ) -> None:
        plain = _text(tmp_path / "plain", topology, circuit)
        wound = _text(tmp_path / "wound", topology, circuit,
                      ul_tap=SCREEN_TAP, cathode_winding=GAMMA)
        assert wound == plain

    @pytest.mark.parametrize("circuit", sorted(TRANSFORMER_CIRCUITS))
    def test_a_triode_has_no_screen_to_tap(
        self, tmp_path, circuit: str,
    ) -> None:
        plain = _text(tmp_path / "plain", TOPOLOGY_TRIODE, circuit)
        tapped = _text(tmp_path / "tapped", TOPOLOGY_TRIODE, circuit,
                       ul_tap=SCREEN_TAP)
        assert tapped == plain


class TestSingleEndedWindings:

    def _wound(self, tmp_path, **windings: float) -> str:
        return _text(tmp_path, TOPOLOGY_PENTODE, CIRCUIT_SE_XFMR, **windings)

    def test_cathode_winding(self, tmp_path) -> None:
        content = self._wound(tmp_path, cathode_winding=GAMMA)
        assert _henry(content, "Lk") == pytest.approx(
            L_PRIMARY * GAMMA ** 2, rel=1e-5)
        assert _rser(content, "Lk") == pytest.approx(RA_DC_OHM * GAMMA)
        # dotted like the anode winding (at the supply end), live end up
        assert _winding_ends(content, "Lk") == ("kfb", "0")
        assert _coupled(content) == ["L1", "L2", "Lk", COUPLING]
        nets = set(_nets(content).values())
        assert nets == {"0", "kfb", "sg"}
        # the cathode resistor returns to the winding, not to ground
        assert list(_nets(content).values()).count("kfb") == 2
        assert "Ls" not in _symbols(content)

    @pytest.mark.parametrize("tap, ends", [
        (SCREEN_TAP, ("0", "sfb")),
        (-SCREEN_TAP, ("sfb", "0")),
    ])
    def test_screen_winding(
        self, tmp_path, tap: float, ends: Tuple[str, str],
    ) -> None:
        content = self._wound(tmp_path, ul_tap=tap)
        assert _henry(content, "Ls") == pytest.approx(
            L_PRIMARY * tap ** 2, rel=1e-5)
        assert _rser(content, "Ls") == pytest.approx(RA_DC_OHM * abs(tap))
        assert _winding_ends(content, "Ls") == ends
        assert _coupled(content) == ["L1", "L2", "Ls", COUPLING]
        assert list(_nets(content).values()).count("sfb") == 2
        assert "Lk" not in _symbols(content)

    def test_both_windings(self, tmp_path) -> None:
        content = self._wound(
            tmp_path, ul_tap=SCREEN_TAP, cathode_winding=GAMMA)
        assert _coupled(content) == ["L1", "L2", "Lk", "Ls", COUPLING]
        assert re.findall(r"\{[a-z_0-9]+\}", content) == []
        # the two windings do not land on top of each other
        assert (_symbols(content)["Lk"]["SYMBOL"]
                != _symbols(content)["Ls"]["SYMBOL"])

    def test_a_negative_cathode_winding_is_refused(self, tmp_path) -> None:
        with pytest.raises(ValueError):
            self._wound(tmp_path, cathode_winding=-GAMMA)


class TestPairWindings:

    @pytest.mark.parametrize("topology", TOPOLOGIES)
    def test_cathode_windings_of_a_pair(
        self, tmp_path, topology: str,
    ) -> None:
        content = _text(tmp_path, topology, CIRCUIT_PP,
                        cathode_winding=GAMMA)
        names = set(_symbols(content))
        assert {"La", "Lb", "L2", "Rload", "Lka", "Lkb"} <= names
        assert "Ra1" not in names
        assert re.findall(r"\{[a-z_0-9]+\}", content) == []
        for half in ("La", "Lb"):
            assert _henry(content, half) == pytest.approx(
                L_PAIR_HALF, rel=1e-5)
            assert _rser(content, half) == pytest.approx(RA_DC_OHM)
        # the secondary reflects the load to the WHOLE primary
        assert _henry(content, "L2") == pytest.approx(
            4.0 * L_PAIR_HALF * R_LOAD_OHM / RAA_OHM, rel=2e-3)
        for winding in ("Lka", "Lkb"):
            assert _henry(content, winding) == pytest.approx(
                L_PAIR_HALF * GAMMA ** 2, rel=1e-5)
            assert _rser(content, winding) == pytest.approx(
                RA_DC_OHM * GAMMA)
        assert _coupled(content) == [
            "La", "Lb", "L2", "Lka", "Lkb", COUPLING]

    @pytest.mark.parametrize("topology", TOPOLOGIES)
    def test_each_cathode_winding_is_phased_to_its_own_half(
        self, tmp_path, topology: str,
    ) -> None:
        """The half of tube A is dotted at the anode, that of tube B at
        the supply: the cathode windings mirror it."""
        content = _text(tmp_path, topology, CIRCUIT_PP,
                        cathode_winding=GAMMA)
        assert _symbols(content)["La"]["SYMBOL"].endswith("R180")
        assert _symbols(content)["Lb"]["SYMBOL"].endswith("R0")
        assert _winding_ends(content, "Lka") == ("0", "kfba")
        assert _winding_ends(content, "Lkb") == ("kfbb", "0")

    @pytest.mark.parametrize("tap, ends_a, ends_b", [
        (SCREEN_TAP, ("sga", "sg"), ("sg", "sgb")),
        (-SCREEN_TAP, ("sg", "sga"), ("sgb", "sg")),
    ])
    def test_screen_windings(
        self, tmp_path, tap: float,
        ends_a: Tuple[str, str], ends_b: Tuple[str, str],
    ) -> None:
        content = _text(tmp_path, TOPOLOGY_PENTODE, CIRCUIT_PP, ul_tap=tap)
        assert _winding_ends(content, "Lsa") == ends_a
        assert _winding_ends(content, "Lsb") == ends_b
        for winding in ("Lsa", "Lsb"):
            assert _henry(content, winding) == pytest.approx(
                L_PAIR_HALF * tap ** 2, rel=1e-5)
            assert _rser(content, winding) == pytest.approx(
                RA_DC_OHM * abs(tap))
        assert _coupled(content) == [
            "La", "Lb", "L2", "Lsa", "Lsb", COUPLING]
        # each screen sits on its own winding, the supply on its net
        nets = list(_nets(content).values())
        assert nets.count("sga") == 2 and nets.count("sgb") == 2
        assert nets.count("sg") == 3

    def test_without_a_screen_winding_both_screens_share_the_supply(
        self, tmp_path,
    ) -> None:
        content = _text(tmp_path, TOPOLOGY_PENTODE, CIRCUIT_PP,
                        cathode_winding=GAMMA)
        nets = list(_nets(content).values())
        assert nets.count("sg") == 3
        assert "sga" not in nets and "sgb" not in nets


# ── what LTspice makes of the schematics ──

def _netlist(asc: Path) -> str:
    subprocess.run([LTSPICE_EXE, "-netlist", str(asc)],
                   capture_output=True, timeout=LTSPICE_TIMEOUT_S)
    return asc.with_suffix(".net").read_text(
        encoding="utf-8", errors="replace")


def _elements(netlist: str) -> Dict[str, List[str]]:
    """Every element of a netlist: its name -> the rest of its line."""
    found: Dict[str, List[str]] = {}
    for line in netlist.splitlines():
        tokens = line.split(";")[0].split()
        if not tokens or not tokens[0][0].isalpha():
            continue
        # a subcircuit instance comes as its prefix, a separator and the
        # name it has on the sheet
        name = re.split(r"[^A-Za-z0-9_]", tokens[0])[-1]
        found[name] = tokens[1:]
    return found


def _pins(name: str, tokens: List[str]) -> List[str]:
    """Nodes an element is attached to."""
    if name.startswith("K"):
        return []
    if name.startswith("X"):
        return tokens[:-1]              # the last token names the model
    return tokens[:2]


def _assert_wired(netlist: str) -> None:
    """Nothing in the netlist hangs loose.

    LTspice names a pin nothing is attached to ``NC_nn``; a NAMED net
    with a single pin on it is just as loose, only quieter; and a
    winding that is not in the coupling statement is not on the core.
    """
    assert "NC_" not in netlist, netlist
    elements = _elements(netlist)
    attached: Dict[str, int] = {}
    for name, tokens in elements.items():
        for node in _pins(name, tokens):
            attached[node] = attached.get(node, 0) + 1
    assert attached, netlist
    loose = sorted(node for node, count in attached.items()
                   if count < 2 and node != "0")
    assert loose == [], (loose, netlist)
    windings = {name for name in elements if name.startswith("L")}
    on_the_core = {winding for name, tokens in elements.items()
                   if name.startswith("K") for winding in tokens[:-1]}
    assert on_the_core == windings, netlist


def _simulate(folder: Path, topology: str, circuit: str,
              **windings: float) -> Tuple[Dict, Dict[str, List[str]]]:
    """Run the schematic with a fitted tube model; returns the traces
    and the nodes of every netlist element."""
    asc = _generate(folder, topology, circuit, **windings)
    fit_and_export_spice(
        str(folder / f"{TUBE_OF[topology]}.sub"), TUBE_OF[topology],
        _points(topology), topology=topology, model_type=MODEL_TYPE_KOREN)
    subprocess.run([LTSPICE_EXE, "-b", str(asc)],
                   capture_output=True, timeout=LTSPICE_TIMEOUT_S)
    raw = asc.with_suffix(".raw")
    assert raw.exists(), asc.with_suffix(".log").read_text(errors="replace")
    elements = _elements(asc.with_suffix(".net").read_text(
        encoding="utf-8", errors="replace"))
    return parse_raw(str(raw)), elements


def _volts(traces: Dict, node: str) -> np.ndarray:
    if node == "0":
        return np.zeros(traces["n_points"])
    return get_variable(traces, f"V({node})")


def _follows(traces: Dict, what: Tuple[str, str],
             of: Tuple[str, str]) -> float:
    """Volts of ``what`` per volt of ``of`` (each a pair of nodes, plus
    minus), over the settled second half of the run."""
    half = traces["n_points"] // 2
    y = (_volts(traces, what[0]) - _volts(traces, what[1]))[half:]
    x = (_volts(traces, of[0]) - _volts(traces, of[1]))[half:]
    x = x - x.mean()
    assert float(np.ptp(x)) > 1.0, "the stage does not swing"
    return float(np.dot(x, y - y.mean()) / np.dot(x, x))


@pytest.mark.ltspice
@requires_ltspice
class TestNothingIsLeftUnconnected:
    """Every schematic, as LTspice reads it (see ``_assert_wired``)."""

    @pytest.mark.parametrize("topology", TOPOLOGIES)
    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_plain_stage(self, tmp_path, topology: str, circuit: str) -> None:
        _assert_wired(_netlist(_generate(tmp_path, topology, circuit)))

    @pytest.mark.parametrize("topology", TOPOLOGIES)
    @pytest.mark.parametrize("circuit", sorted(TRANSFORMER_CIRCUITS))
    @pytest.mark.parametrize("tap", (SCREEN_TAP, -SCREEN_TAP))
    def test_stage_with_windings(
        self, tmp_path, topology: str, circuit: str, tap: float,
    ) -> None:
        _assert_wired(_netlist(_generate(
            tmp_path, topology, circuit, ul_tap=tap, cathode_winding=GAMMA)))

    @pytest.mark.parametrize("cut, what", [
        (r"^FLAG 700 192 0\n", "a pin on nothing"),
        (r"^FLAG 400 496 kfb\n", "a named net with one pin"),
        (r" Lk(?= 0\.)", "a winding off the core"),
    ])
    def test_the_check_sees_what_hangs_loose(
        self, tmp_path, cut: str, what: str,
    ) -> None:
        asc = _generate(tmp_path, TOPOLOGY_TRIODE, CIRCUIT_SE_XFMR,
                        cathode_winding=GAMMA)
        text = asc.read_text(encoding="utf-8")
        _assert_wired(_netlist(asc))
        broken = re.sub(cut, "", text, flags=re.MULTILINE)
        assert broken != text, what
        asc.write_text(broken, encoding="utf-8")
        with pytest.raises(AssertionError):
            _assert_wired(_netlist(asc))


@pytest.mark.ltspice
@requires_ltspice
class TestPairIsWiredTubeForTube:
    """Being connected is not being connected RIGHT: a tube drawn the
    wrong way round has its grid on the screen supply and nothing hangs
    loose."""

    @pytest.mark.parametrize("topology", TOPOLOGIES)
    @pytest.mark.parametrize("windings", [
        {}, {"cathode_winding": GAMMA},
        {"ul_tap": SCREEN_TAP, "cathode_winding": GAMMA},
    ])
    def test_grids_cathodes_and_screens(
        self, tmp_path, topology: str, windings: Dict[str, float],
    ) -> None:
        elements = _elements(_netlist(_generate(
            tmp_path, topology, CIRCUIT_PP, **windings)))
        tube_a, tube_b = elements["X1"], elements["X2"]
        # anode, grid, cathode (and screen): each grid on its own input
        assert tube_a[1] == elements["V2"][0]
        assert tube_b[1] == elements["V4"][0]
        assert tube_a[1] != tube_b[1]
        assert tube_a[0] != tube_b[0]
        # each cathode straight on its return: ground or its own winding
        cathodes = (["kfba", "kfbb"] if windings.get("cathode_winding")
                    else ["0", "0"])
        assert [tube_a[2], tube_b[2]] == cathodes
        # a screen supply exists exactly where there are screens
        assert ("V5" in elements) == (topology == TOPOLOGY_PENTODE)
        supply = elements["V5"][0] if "V5" in elements else None
        screens = [tube[3] for tube in (tube_a, tube_b)
                   if topology == TOPOLOGY_PENTODE]
        wound = bool(windings.get("ul_tap")) and bool(screens)
        expected = ["sga", "sgb"] if wound else [supply] * len(screens)
        assert screens == expected
        assert len(tube_a) == len(tube_b) == (
            5 if topology == TOPOLOGY_PENTODE else 4)


@pytest.mark.ltspice
@requires_ltspice
class TestWindingsDoWhatTheStageModelSays:

    def test_the_secondary_carries_the_load(self, tmp_path) -> None:
        traces, elements = _simulate(
            tmp_path, TOPOLOGY_PENTODE, CIRCUIT_SE_XFMR)
        supply, anode = elements["L1"][:2]
        load = [n for n in elements["Rload"][:2] if n != "0"]
        assert len(load) == 1
        turns = math.sqrt(RA_OHM / R_LOAD_OHM)
        ratio = _follows(traces, (load[0], "0"), (supply, anode))
        assert abs(ratio) == pytest.approx(1.0 / turns, rel=TURNS_REL)

    def test_single_ended_stage(self, tmp_path) -> None:
        traces, elements = _simulate(
            tmp_path, TOPOLOGY_PENTODE, CIRCUIT_SE_XFMR,
            ul_tap=SCREEN_TAP, cathode_winding=GAMMA)
        anode_winding = tuple(elements["L1"][:2])     # supply, anode
        # the cathode rises as the anode falls below the supply
        assert _follows(traces, ("kfb", "0"), anode_winding) == pytest.approx(
            GAMMA, rel=TURNS_REL)
        # ... and the screen goes down with its anode
        screen = elements["V3"][0]
        assert _follows(traces, (screen, "0"), anode_winding) == pytest.approx(
            -SCREEN_TAP, rel=TURNS_REL)

    def test_a_reversed_screen_winding_moves_the_screen_the_other_way(
        self, tmp_path,
    ) -> None:
        traces, elements = _simulate(
            tmp_path, TOPOLOGY_PENTODE, CIRCUIT_SE_XFMR,
            ul_tap=-SCREEN_TAP, cathode_winding=SCREEN_TAP)
        anode_winding = tuple(elements["L1"][:2])
        screen = elements["V3"][0]
        # equal and opposite to the cathode winding: the screen rides
        # on the cathode
        assert _follows(traces, (screen, "kfb"), anode_winding) == (
            pytest.approx(0.0, abs=0.05))
        assert _follows(traces, (screen, "0"), anode_winding) == pytest.approx(
            SCREEN_TAP, rel=TURNS_REL)

    def test_pair(self, tmp_path) -> None:
        traces, elements = _simulate(
            tmp_path, TOPOLOGY_PENTODE, CIRCUIT_PP,
            ul_tap=SCREEN_TAP, cathode_winding=GAMMA)
        anode_a, tap = elements["La"][:2]
        tap_b, anode_b = elements["Lb"][:2]
        assert tap == tap_b
        half_a, half_b = (tap, anode_a), (tap, anode_b)
        # the anodes swing against each other
        assert _follows(traces, half_b, half_a) == pytest.approx(
            -1.0, rel=TURNS_REL)
        for cathode, screen, half in (("kfba", "sga", half_a),
                                      ("kfbb", "sgb", half_b)):
            assert _follows(traces, (cathode, "0"), half) == pytest.approx(
                GAMMA, rel=TURNS_REL)
            assert _follows(traces, (screen, "sg"), half) == pytest.approx(
                -SCREEN_TAP, rel=TURNS_REL)
        # both tubes work: the currents of the two halves swing alike
        swings = [float(np.ptp(get_variable(traces, f"I({half})")))
                  for half in ("La", "Lb")]
        assert min(swings) > 1e-3
        assert swings[0] == pytest.approx(swings[1], rel=0.1)
        # the load sits across the secondary of the whole primary
        turns = math.sqrt(RAA_OHM / R_LOAD_OHM)
        assert abs(_follows(traces, ("out", "0"), (anode_b, anode_a))) == (
            pytest.approx(1.0 / turns, rel=TURNS_REL))


# ── from the amplifier panel to the generator ──

class TestPanelValuesReachTheSchematic:

    @staticmethod
    def _params(**overrides: object) -> AmpParams:
        fields: Dict[str, object] = dict(
            circuit=CIRCUIT_PP, ub=310.0, ra=5.2, ra_dc=0.15, pp_raa=8.0,
            pp_ra_dc=0.07, ug2_filter=280.0, ul_tap=-0.2,
            cathode_winding=0.15, ug1_bias=-9.5, half_swing=6.5)
        fields.update(overrides)
        return AmpParams(**fields)

    def test_what_the_panel_contributes(self) -> None:
        got = export_manager.amp_schematic_params(self._params(
            cf_rk=2.2, cf_rl=0.47))
        assert asdict(got) == {
            "circuit": CIRCUIT_PP, "cathode_rest_v": 0.0,
            "r_load": "8", "f_low": 20.0,       # (those of the dialog come later)
            "ub": 310.0, "ra_ohm": "5.2k", "rk_ohm": "1.5k",
            "ra_dc_ohm": "150", "pp_ra_dc_ohm": "70", "ug2": 280.0,
            "measured_at": 280.0,
            "ra_aa_ohm": "8.0k", "ul_tap": -0.2, "cathode_winding": 0.15,
            "ug1_bias": -9.5, "half_swing": 6.5,
            "screen_resistor_ohm": 0.0, "screen_bypass": False,
            "cf_rk_ohm": "2.2k", "cf_rl_ohm": "470",
        }

    @pytest.mark.parametrize("supply, fed_from", [(None, 310.0),
                                                  (265.0, 265.0)])
    def test_a_screen_resistor_brings_what_feeds_it(
        self, supply: Optional[float], fed_from: float,
    ) -> None:
        """With a resistor the screen is no longer on the voltage the
        tube was measured at (280 V here): the schematic gets the supply
        of the resistor — the one set for it or the anode supply."""
        got = export_manager.amp_schematic_params(self._params(
            screen_resistor=4.7, screen_supply=supply, screen_bypass=True))
        assert got.screen_resistor_ohm == pytest.approx(4700.0)
        assert got.screen_bypass is True
        assert got.ug2 == fed_from

    def test_a_capacitor_needs_a_resistor_to_stand_across(self) -> None:
        got = export_manager.amp_schematic_params(self._params(
            screen_resistor=None, screen_supply=265.0, screen_bypass=True))
        assert got.screen_bypass is False
        assert got.screen_resistor_ohm == 0.0 and got.ug2 == 280.0

    @pytest.mark.parametrize("found, written", [
        (138.26, "138.3"), (2210.0, "2210"), (0.0, "0.001")])
    def test_the_resistor_that_sets_the_bias(self, found: float, written: str) -> None:
        got = export_manager.amp_schematic_params(self._params(), None, found)
        assert (got.rk_ohm, got.cathode_rest_v) == (written, 9.5)

    def test_an_unset_swing_takes_the_one_analysed(self) -> None:
        unset = self._params(half_swing=None)
        assert export_manager.amp_schematic_params(
            unset, 23.5).half_swing == 23.5
        assert export_manager.amp_schematic_params(
            unset, None).half_swing == 0.0
        # a swing set on the panel is the swing
        assert export_manager.amp_schematic_params(
            self._params(), 23.5).half_swing == 6.5

    def test_a_stage_without_windings_and_small_loads(self) -> None:
        got = export_manager.amp_schematic_params(self._params(
            ra=0.47, ul_tap=None, cathode_winding=None, ug2_filter=None,
            half_swing=None))
        assert got.ra_ohm == "470"
        assert (got.ul_tap, got.cathode_winding) == (0.0, 0.0)
        # no screen level chosen: left to the scan
        assert got.ug2 is None
        # an unset swing stays unset: the generator knows what it means
        assert got.half_swing == 0.0 and got.ug1_bias == -9.5

    def test_main_window_hands_the_panel_over(self, monkeypatch) -> None:
        params = self._params()
        seen: Dict[str, object] = {}
        monkeypatch.setattr(plots_export, "export_spice",
                            lambda **kwargs: seen.update(kwargs))
        exports = exports_of(
            types.SimpleNamespace(
                points=[], series_labels={}, series_models={},
                series_model_parents={}, series_list=lambda: {},
                series_topology=lambda sid: TOPOLOGY_PENTODE,
                series_tube_type=lambda sid: "EL84"),
            # the stage of the panel as the window analyses it: the
            # snapshot alone holds no screen level
            stage=types.SimpleNamespace(
                as_analysed=lambda: params,
                half_swing=lambda asked: (
                    4.25 if asked is params else pytest.fail("other params")),
                engine=types.SimpleNamespace(self_bias_ohm=lambda asked: (
                    321.0 if asked is params else pytest.fail("other params")))))
        exports.spice()
        assert seen["amp_params"] == export_manager.amp_schematic_params(
            params, self_bias_ohm=321.0)
        # ... and, with the swing left unset, the one the analysis took
        params.half_swing = None
        exports.spice()
        assert seen["amp_params"].half_swing == 4.25

    def test_the_swing_the_analysis_takes(self) -> None:
        params = self._params(half_swing=None)
        asked: List[object] = []

        def working_line(seen: object) -> object:
            asked.append(seen)
            return types.SimpleNamespace(hd={"half_swing": 11.5})

        stage = types.SimpleNamespace(engine=types.SimpleNamespace(
            has_data=True, compute_working_line=working_line))
        swing = StageOfThePanel.half_swing(stage, params)
        assert swing == 11.5 and asked == [params]
        # no numbers, no swing
        stage.engine.compute_working_line = (
            lambda seen: types.SimpleNamespace(hd=None))
        assert StageOfThePanel.half_swing(stage, params) is None
        # nothing to analyse: nothing is computed
        stage.engine = types.SimpleNamespace(
            has_data=False,
            compute_working_line=lambda seen: pytest.fail("no data"))
        assert StageOfThePanel.half_swing(stage, params) is None

    @pytest.mark.parametrize("circuit, winding_ohm", [
        (CIRCUIT_SE_XFMR, "150"), (CIRCUIT_PP, "70"),
        (CIRCUIT_SE, "150"), (CIRCUIT_CF, "150"),
    ])
    def test_export_hands_the_windings_to_the_generator(
        self, tmp_path, monkeypatch, circuit: str, winding_ohm: str,
    ) -> None:
        out = SpiceExport(monkeypatch, tmp_path, file="EL84.sub", circuit=circuit,
                          amp_schematic=True)
        export_manager.export_spice(
            parent=None, points=[{"ua": 1.0, "ug1": -1.0, "ia": 1.0}],
            tube_type="EL84",
            amp_params=export_manager.amp_schematic_params(self._params(
                screen_resistor=4.7, screen_bypass=True, cf_rk=2.2,
                cf_rl=0.47)))
        (stage,) = out.stages
        assert out.told
        assert stage.screen_resistor_ohm == pytest.approx(4700.0)
        assert stage.screen_bypass is True
        assert (stage.cf_rk_ohm, stage.cf_rl_ohm) == ("2.2k", "470")
        # fed from the anode supply, not from the measured 280 V
        assert stage.ug2 == 310.0
        assert stage.circuit == circuit
        assert (stage.ul_tap, stage.cathode_winding) == (-0.2, 0.15)
        # (the drive of the pair is no drive of a follower, which carries its output)
        assert (stage.ug1_bias, stage.half_swing) == (-9.5, 0.0 if circuit == CIRCUIT_CF else 6.5)
        assert stage.winding_ohm == winding_ohm
        assert stage.ra_ohm == "5.2k"
        assert stage.ra_aa_ohm == "8.0k"

    @pytest.mark.parametrize("circuit, swing", [(CIRCUIT_CF, 30.0), (CIRCUIT_SE, 0.0), (CIRCUIT_PP, 0.0)])
    def test_the_drive_of_a_follower_stays_with_it(self, tmp_path, monkeypatch, circuit: str, swing: float) -> None:
        """30 V of it went into the resistive stage of an ECC82 biased at -7 V."""
        out = SpiceExport(monkeypatch, tmp_path, file="ECC82.sub", circuit=circuit, amp_schematic=True)
        export_manager.export_spice(
            parent=None, points=[{"ua": 1.0, "ug1": -1.0, "ia": 1.0}], tube_type="ECC82",
            amp_params=export_manager.amp_schematic_params(self._params(circuit=CIRCUIT_CF, half_swing=30.0)))
        assert [stage.half_swing for stage in out.stages] == [swing]

    def test_export_hands_over_the_screen_level_of_the_panel(
        self, tmp_path, monkeypatch,
    ) -> None:
        """... and, with none chosen, leaves it to the generator."""
        out = SpiceExport(monkeypatch, tmp_path, circuit=CIRCUIT_PP, amp_schematic=True)
        for chosen in (280.0, None):
            export_manager.export_spice(
                parent=None, points=[{"ua": 1.0, "ug1": -1.0, "ia": 1.0}],
                tube_type="EL84",
                amp_params=export_manager.amp_schematic_params(
                    self._params(ug2_filter=chosen)))
        assert [stage.ug2 for stage in out.stages] == [280.0, None]


class TestTheExportDialogExplainsTheSchematic:
    """What the amplifier schematic is, which stage to pick and what the
    load is for — said where the choice is made."""

    TIPS = {
        "cb_amp_schematic": "tip.Spice_amp_asc",
        "amp_circuit_combo": "tip.Spice_amp_circuit",
        "rload_combo": "tip.Spice_rload",
    }

    def test_every_control_of_the_schematic_has_its_tooltip(
        self, qapp,
    ) -> None:
        from i18n_setup import t

        dialog = export_manager.SpiceExportDialog()
        try:
            for widget, key in self.TIPS.items():
                tip = getattr(dialog, widget).toolTip()
                assert tip == t(key) and tip != key, widget
        finally:
            dialog.close()
        assert len(set(self.TIPS.values())) == len(self.TIPS)

# ── the operating point of the analysis in a transformer stage ──

def _source(content: str, name: str) -> str:
    return _symbols(content)[name]["Value"]


class TestOperatingPointOfThePanel:
    """Bias and drive go on the grid source of a transformer stage; the
    pentode here was scanned from -15 V to 0 V of grid."""

    GRID_LOW, GRID_HIGH = -15.0, 0.0

    def test_the_scan_is_what_the_cases_assume(self) -> None:
        levels = sorted({p["ug1"] for p in _points(TOPOLOGY_PENTODE)})
        assert (levels[0], levels[-1]) == (self.GRID_LOW, self.GRID_HIGH)

    @pytest.mark.parametrize("bias, swing, expected", [
        (-9.5, 6.5, "SINE(-9.5 6.5 1k)"),           # as given
        (-9.5, 0.0, "SINE(-9.5 5.5 1k)"),           # as far as measured
        (-4.0, 0.0, "SINE(-4 4 1k)"),               # ... on the short side
        (None, 0.0, "SINE(-7.5 7.5 1k)"),           # middle of the scan
        (None, 2.0, "SINE(-7.5 2 1k)"),
        (-20.0, 0.0, "SINE(-20 3.75 1k)"),          # outside: a quarter
        (-15.0, 0.0, "SINE(-15 3.75 1k)"),          # at the edge: no room
        (-20.0, 1.25, "SINE(-20 1.25 1k)"),
    ])
    def test_single_ended(
        self, tmp_path, bias: Optional[float], swing: float, expected: str,
    ) -> None:
        content = _text(tmp_path, TOPOLOGY_PENTODE, CIRCUIT_SE_XFMR,
                        ug1_bias=bias, half_swing=swing)
        assert _source(content, "V2") == expected

    @pytest.mark.parametrize("topology", TOPOLOGIES)
    def test_single_ended_of_either_kind(
        self, tmp_path, topology: str,
    ) -> None:
        content = _text(tmp_path, topology, CIRCUIT_SE_XFMR,
                        ug1_bias=-9.5, half_swing=6.5)
        assert _source(content, "V2") == "SINE(-9.5 6.5 1k)"
        assert "Ug1=-9.5V" in content

    @pytest.mark.parametrize("topology", TOPOLOGIES)
    def test_pair_is_driven_in_antiphase_around_the_same_bias(
        self, tmp_path, topology: str,
    ) -> None:
        content = _text(tmp_path, topology, CIRCUIT_PP,
                        ug1_bias=-9.5, half_swing=6.5)
        assert _source(content, "V2") == "SINE(-9.5 6.5 1k)"
        assert _source(content, "V4") == "SINE(-9.5 6.5 1k 0 0 180)"
        assert "Ug1=-9.5V" in content

    def test_windings_do_not_change_the_operating_point(
        self, tmp_path,
    ) -> None:
        plain = _text(tmp_path / "plain", TOPOLOGY_PENTODE, CIRCUIT_PP,
                      ug1_bias=-9.5, half_swing=6.5)
        wound = _text(tmp_path / "wound", TOPOLOGY_PENTODE, CIRCUIT_PP,
                      ug1_bias=-9.5, half_swing=6.5, ul_tap=SCREEN_TAP,
                      cathode_winding=GAMMA)
        for source in ("V1", "V2", "V4", "V5"):
            assert _source(wound, source) == _source(plain, source)


def _fundamental_w(traces: Dict, node: str, load_ohm: float,
                   freq_hz: float = 1000.0, periods: int = 10) -> float:
    """Power of the fundamental a node voltage delivers into a load,
    from the last whole periods of a transient run."""
    time = get_variable(traces, "time")
    start = time[-1] - periods / freq_hz
    window = time >= start
    t, v = time[window], _volts(traces, node)[window]
    span = t[-1] - t[0]
    in_phase = 2.0 / span * np.trapezoid(
        v * np.sin(2.0 * np.pi * freq_hz * t), t)
    quadrature = 2.0 / span * np.trapezoid(
        v * np.cos(2.0 * np.pi * freq_hz * t), t)
    return (in_phase ** 2 + quadrature ** 2) / (2.0 * load_ohm)


@pytest.mark.ltspice
@requires_ltspice
class TestExportedStageIsTheAnalysedStage:
    """The stage of the panel, exported and run in LTspice, delivers the
    power the analysis computed for it."""

    BIAS, SWING = -9.0, 5.0
    # Real windings carry their resistance in the signal path and leak a
    # little, and a single-ended pentode shifts its operating point
    # under a large signal; the analysis has ideal windings and a fixed
    # rest point. Measured: within 1.6 % for the pair, 4 % single-ended.
    # A stage built from another bias, load or winding is tens of
    # percent away.
    POWER_REL = 0.06

    def _engine_power_w(self, circuit: str, **windings: float) -> float:
        model, points = quick_pentode(TUBE_OF[TOPOLOGY_PENTODE])
        engine = AmplifierEngine()
        engine.set_data(points, series_labels={}, srk=None, is_triode=False,
                        series_models={0: model})
        result = engine.analyze(AmpParams(
            circuit=circuit, ub=UB, ra=RA_OHM / 1000.0,
            ra_dc=RA_DC_OHM / 1000.0, pp_raa=RAA_OHM / 1000.0,
            pp_ra_dc=RA_DC_OHM / 1000.0, ug1_bias=self.BIAS,
            half_swing=self.SWING, ug2_filter=250.0,
            hd_method=HD_METHOD_DFT, series_id=0,
            sources=[SOURCE_MEASUREMENTS], pa_max=1000.0, **windings))
        dist = (result.pp_dist if circuit == CIRCUIT_PP
                else result.per_source[SOURCE_MEASUREMENTS].dist)
        assert dist is not None and dist["half_swing"] == self.SWING
        return dist["pout_fund_mw"] / 1000.0

    @pytest.mark.parametrize("circuit", sorted(TRANSFORMER_CIRCUITS))
    @pytest.mark.parametrize("windings", [
        {}, {"cathode_winding": GAMMA},
        {"ul_tap": SCREEN_TAP, "cathode_winding": GAMMA},
    ])
    def test_output_power(
        self, tmp_path, circuit: str, windings: Dict[str, float],
    ) -> None:
        traces, elements = _simulate(
            tmp_path, TOPOLOGY_PENTODE, circuit, ug1_bias=self.BIAS,
            half_swing=self.SWING, **windings)
        load = [n for n in elements["Rload"][:2] if n != "0"][0]
        simulated = _fundamental_w(traces, load, R_LOAD_OHM)
        analysed = self._engine_power_w(circuit, **windings)
        assert analysed > 0.05
        assert simulated == pytest.approx(analysed, rel=self.POWER_REL)


# ── a resistor in series with the screen ──

def _two_pin_nets(content: str, name: str, kind: str) -> Tuple[str, str]:
    """Nets at the two pins of a generated resistor or capacitor."""
    symbol, x, y, rotation = _symbols(content)[name]["SYMBOL"].split()
    assert (symbol, rotation) == (kind, "R0")
    first, second = {"res": ((16, 16), (16, 96)),
                     "cap": ((16, 0), (16, 64))}[kind]
    nets = _nets(content)
    return (nets[(int(x) + first[0], int(y) + first[1])],
            nets[(int(x) + second[0], int(y) + second[1])])


# Outlines of the LTspice symbols the generator places (width, height),
# and the names of the parts it generates.
SYMBOL_SIZE = {"res": (32, 112), "ind": (32, 112), "cap": (32, 64)}
GENERATED = ("Rg2", "Cg2", "Lk", "Ls")

# Where the templates put the screen pin of each tube.
SCREEN_PINS = {
    CIRCUIT_SE: {"": (448, 400)},
    CIRCUIT_SE_XFMR: {"": (448, 400)},
    CIRCUIT_PP: {"a": (348, 400), "b": (552, 400)},
}


def _scan_of_three_screen_levels() -> List[Dict]:
    """The pentode scan repeated at three screen voltages."""
    return [{**point, "ug2": level}
            for level in (150.0, 200.0, 250.0)
            for point in _points(TOPOLOGY_PENTODE)]


class TestScreenVoltageOfTheStage:
    """The screen supply of a schematic is the screen voltage the stage
    was analysed at, whichever levels the scan holds."""

    @staticmethod
    def _content(folder: Path, circuit: str, points: Optional[List[Dict]] = None,
                 ub: float = UB, **fields: object) -> str:
        folder.mkdir(parents=True, exist_ok=True)
        sub = folder / "EL84.sub"
        sub.write_text("* stub\n", encoding="utf-8")
        asc = generate_amp_schematic(
            str(sub), "EL84", points or _scan_of_three_screen_levels(),
            TOPOLOGY_PENTODE, AmpSchematicParams(circuit=circuit, ub=ub, **fields))
        return Path(asc).read_text(encoding="utf-8")

    @pytest.mark.parametrize("circuit, supply", [
        (CIRCUIT_SE, "V3"), (CIRCUIT_SE_XFMR, "V3"), (CIRCUIT_CF, "V3"),
        (CIRCUIT_PP, "V5")])
    def test_the_voltages_between_volts_are_written_as_they_are(
            self, tmp_path, circuit: str, supply: str) -> None:
        """247.5 V of the screen and 299.5 V of the anode are not written a
        volt lower: the schematic is the stage of the analysis."""
        content = self._content(tmp_path, circuit, ub=299.5, ug2=247.5)
        assert (_source(content, "V1"), _source(content, supply)) == ("299.5", "247.5")

    def test_the_middle_level_of_the_scan_with_its_tenths(self, tmp_path) -> None:
        levels = [{**point, "ug2": level} for level in (150.3, 200.4, 250.2)
                  for point in _points(TOPOLOGY_PENTODE)]
        content = self._content(tmp_path, CIRCUIT_SE, points=levels)
        assert _source(content, "V3") == "200.4"

    @pytest.mark.parametrize("circuit, supply", [
        (CIRCUIT_SE, "V3"), (CIRCUIT_SE_XFMR, "V3"), (CIRCUIT_CF, "V3"),
        (CIRCUIT_PP, "V5")])
    def test_the_level_that_was_named(self, tmp_path, circuit: str,
                                      supply: str) -> None:
        content = self._content(tmp_path, circuit, ug2=250.0)
        assert _source(content, supply) == "250"
        assert "=250V" in content

    @pytest.mark.parametrize("circuit, supply", [
        (CIRCUIT_SE, "V3"), (CIRCUIT_SE_XFMR, "V3"), (CIRCUIT_CF, "V3"),
        (CIRCUIT_PP, "V5")])
    def test_none_named_the_middle_level_of_the_scan(
        self, tmp_path, circuit: str, supply: str,
    ) -> None:
        assert _source(self._content(tmp_path, circuit), supply) == "200"


class TestScreenResistorInTheSchematic:

    @pytest.mark.parametrize("bypassed", [False, True])
    @pytest.mark.parametrize("circuit", sorted(SCREEN_RESISTOR_CIRCUITS))
    def test_one_per_tube_between_the_supply_and_the_screen(
        self, tmp_path, circuit: str, bypassed: bool,
    ) -> None:
        content = _text(tmp_path, TOPOLOGY_PENTODE, circuit,
                        screen_resistor_ohm=SCREEN_OHM,
                        screen_bypass=bypassed)
        assert re.findall(r"\{[a-z_0-9]+\}", content) == []
        nets = _nets(content)
        for tag, pin in SCREEN_PINS[circuit].items():
            screen = "g2" + tag
            assert nets[pin] == screen
            assert _two_pin_nets(content, "Rg2" + tag, "res") == (
                "sg", screen)
            assert float(_symbols(content)["Rg2" + tag]["Value"]) == (
                pytest.approx(SCREEN_OHM))
            if bypassed:
                assert _two_pin_nets(content, "Cg2" + tag, "cap") == (
                    "sg", screen)
                assert float(_symbols(content)["Cg2" + tag]["Value"]) == (
                    pytest.approx(SCREEN_HOLD_S / SCREEN_OHM, rel=1e-3))
            else:
                assert "Cg2" + tag not in _symbols(content)
        # nothing lands on top of anything else
        placed = [value["SYMBOL"] for value in _symbols(content).values()]
        assert len(set(placed)) == len(placed)

    @pytest.mark.parametrize("circuit", sorted(SCREEN_RESISTOR_CIRCUITS))
    def test_without_one_the_screen_sits_on_what_feeds_it(
        self, tmp_path, circuit: str,
    ) -> None:
        content = _text(tmp_path, TOPOLOGY_PENTODE, circuit)
        nets = _nets(content)
        for pin in SCREEN_PINS[circuit].values():
            assert nets[pin] == "sg"

    def test_behind_a_screen_winding_of_a_pair(self, tmp_path) -> None:
        """Each resistor between the far end of the winding of its own
        tube and the screen of that tube."""
        content = _text(tmp_path, TOPOLOGY_PENTODE, CIRCUIT_PP,
                        ul_tap=SCREEN_TAP, screen_resistor_ohm=SCREEN_OHM,
                        screen_bypass=True)
        for tag in ("a", "b"):
            assert _two_pin_nets(content, "Rg2" + tag, "res") == (
                "sg" + tag, "g2" + tag)
            assert _two_pin_nets(content, "Cg2" + tag, "cap") == (
                "sg" + tag, "g2" + tag)
        assert _winding_ends(content, "Lsa") == ("sga", "sg")
        placed = [value["SYMBOL"] for value in _symbols(content).values()]
        assert len(set(placed)) == len(placed)

    def test_behind_a_screen_winding_of_a_single_tube(self, tmp_path) -> None:
        """The screen supply stands on the winding; the resistor follows
        the supply."""
        content = _text(tmp_path, TOPOLOGY_PENTODE, CIRCUIT_SE_XFMR,
                        ul_tap=SCREEN_TAP, screen_resistor_ohm=SCREEN_OHM)
        assert _two_pin_nets(content, "Rg2", "res") == ("sg", "g2")
        assert _winding_ends(content, "Ls") == ("0", "sfb")
        nets = _nets(content)
        assert nets[(560, 400)] == "sg" and nets[(560, 480)] == "sfb"

    @pytest.mark.parametrize("bypassed, note", [
        (False, " via Rg2=22000\n"), (True, " via Rg2=22000 || Cg2\n")])
    def test_the_sheet_says_so(self, tmp_path, bypassed: bool,
                               note: str) -> None:
        content = _text(tmp_path, TOPOLOGY_PENTODE, CIRCUIT_PP, ug2=300.0,
                        screen_resistor_ohm=SCREEN_OHM,
                        screen_bypass=bypassed)
        assert "Ug2=300V" + note in content
        assert " via Rg2" not in _text(
            tmp_path / "plain", TOPOLOGY_PENTODE, CIRCUIT_PP)

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_a_triode_has_no_screen_to_put_it_at(
        self, tmp_path, circuit: str,
    ) -> None:
        plain = _text(tmp_path / "plain", TOPOLOGY_TRIODE, circuit)
        fed = _text(tmp_path / "fed", TOPOLOGY_TRIODE, circuit,
                    screen_resistor_ohm=SCREEN_OHM, screen_bypass=True)
        assert fed == plain

    def test_a_follower_takes_none(self, tmp_path) -> None:
        plain = _text(tmp_path / "plain", TOPOLOGY_PENTODE, CIRCUIT_CF)
        fed = _text(tmp_path / "fed", TOPOLOGY_PENTODE, CIRCUIT_CF,
                    screen_resistor_ohm=SCREEN_OHM, screen_bypass=True)
        assert fed == plain
        assert SCREEN_RESISTOR_CIRCUITS == CIRCUITS - {CIRCUIT_CF}

    def test_a_negative_resistor_is_refused(self, tmp_path) -> None:
        with pytest.raises(ValueError):
            _text(tmp_path, TOPOLOGY_PENTODE, CIRCUIT_PP,
                  screen_resistor_ohm=-1.0)

    @pytest.mark.parametrize("circuit", sorted(SCREEN_RESISTOR_CIRCUITS))
    def test_the_generated_parts_are_drawn_apart(
        self, tmp_path, circuit: str,
    ) -> None:
        """A symbol drawn across another reads as one part with a wrong
        value: LTspice still wires both, the sheet lies to the eye."""
        content = _text(tmp_path, TOPOLOGY_PENTODE, circuit,
                        ul_tap=SCREEN_TAP, cathode_winding=GAMMA,
                        screen_resistor_ohm=SCREEN_OHM, screen_bypass=True)
        boxes = []
        for name, part in _symbols(content).items():
            kind, x, y, _rotation = part["SYMBOL"].split()
            if kind not in SYMBOL_SIZE or not name.startswith(GENERATED):
                continue
            width, height = SYMBOL_SIZE[kind]
            boxes.append((name, int(x), int(y), width, height))
        assert len(boxes) >= (2 if circuit == CIRCUIT_SE else 4)
        for i, (name, x, y, width, height) in enumerate(boxes):
            for other, ox, oy, owidth, oheight in boxes[i + 1:]:
                apart = (x + width <= ox or ox + owidth <= x
                         or y + height <= oy or oy + oheight <= y)
                assert apart, (name, other)


@pytest.mark.ltspice
@requires_ltspice
class TestScreenResistorAsLTspiceReadsIt:

    @pytest.mark.parametrize("bypassed", [False, True])
    @pytest.mark.parametrize("windings", [
        {}, {"ul_tap": SCREEN_TAP, "cathode_winding": GAMMA}])
    @pytest.mark.parametrize("circuit", sorted(SCREEN_RESISTOR_CIRCUITS))
    def test_nothing_hangs_loose_and_the_screen_is_behind_it(
        self, tmp_path, circuit: str, windings: Dict[str, float],
        bypassed: bool,
    ) -> None:
        netlist = _netlist(_generate(
            tmp_path, TOPOLOGY_PENTODE, circuit,
            screen_resistor_ohm=SCREEN_OHM, screen_bypass=bypassed,
            **windings))
        _assert_wired(netlist)
        elements = _elements(netlist)
        for tube, tag in (("X1", ""), ("X2", "b")):
            if tube not in elements:
                continue
            tag = "a" if (tube == "X1" and "X2" in elements) else tag
            screen = elements[tube][3]
            assert screen == "g2" + tag
            ends = set(elements["Rg2" + tag][:2])
            assert screen in ends and len(ends) == 2
            # the other end is what would feed the screen without it
            (feed,) = ends - {screen}
            assert feed != "0" and feed != elements[tube][0]
            assert ("Cg2" + tag in elements) is bypassed
            if bypassed:
                assert set(elements["Cg2" + tag][:2]) == ends

    def test_the_check_sees_a_screen_left_on_its_supply(
        self, tmp_path,
    ) -> None:
        """A resistor drawn beside a screen that still sits on the
        supply hangs by one end."""
        asc = _generate(tmp_path, TOPOLOGY_PENTODE, CIRCUIT_SE_XFMR,
                        screen_resistor_ohm=SCREEN_OHM)
        text = asc.read_text(encoding="utf-8")
        broken = text.replace("FLAG 448 400 g2\n", "FLAG 448 400 sg\n")
        assert broken != text
        asc.write_text(broken, encoding="utf-8")
        with pytest.raises(AssertionError):
            _assert_wired(_netlist(asc))


# ── a cathode follower ──

FOLLOWER_BIAS, FOLLOWER_SWING = -8.0, 30.0
FOLLOWER_RK_K, FOLLOWER_RL_K = 2.2, 10.0
# Where each kind of tube works as a follower in class A.
FOLLOWER_STAGE = {
    TOPOLOGY_TRIODE: dict(bias=-6.0, swing=20.0, rk_k=10.0, rl_k=22.0),
    TOPOLOGY_PENTODE: dict(bias=FOLLOWER_BIAS, swing=FOLLOWER_SWING,
                           rk_k=FOLLOWER_RK_K, rl_k=FOLLOWER_RL_K),
}


def _follower(folder: Path, topology: str, **overrides: object) -> Path:
    fields: Dict[str, object] = dict(
        ug1_bias=FOLLOWER_BIAS, half_swing=FOLLOWER_SWING,
        cf_rk_ohm=f"{FOLLOWER_RK_K}k", cf_rl_ohm=f"{FOLLOWER_RL_K:g}k")
    fields.update(overrides)
    return _generate(folder, topology, CIRCUIT_CF, **fields)


class TestFollowerIsExportedAsAnalysed:
    """The bias of a follower is its grid-to-cathode voltage and its
    load hangs on a capacitor: the schematic says both."""

    @pytest.mark.parametrize("topology", TOPOLOGIES)
    def test_its_loads_are_those_of_the_panel(
        self, tmp_path, topology: str,
    ) -> None:
        content = _follower(tmp_path, topology).read_text(encoding="utf-8")
        parts = _symbols(content)
        assert parts["Rk"]["Value"] == "2.2k"
        assert parts["Rl"]["Value"] == "10k"
        # the load is behind a capacitor that is nothing to the signal
        reactance = 1.0 / (2.0 * math.pi * 1000.0
                           * float(parts["Cout"]["Value"]))
        assert reactance == pytest.approx(1e-2 * 10000.0, rel=1e-3)
        assert _two_pin_nets(content, "Cout", "cap") == ("k", "out")
        assert _two_pin_nets(content, "Rl", "res") == ("out", "0")
        assert _two_pin_nets(content, "Rk", "res") == ("k", "0")

    @pytest.mark.parametrize("topology", TOPOLOGIES)
    def test_the_grid_source_stands_on_the_cathode_at_rest(
        self, tmp_path, topology: str,
    ) -> None:
        content = _follower(tmp_path, topology).read_text(encoding="utf-8")
        assert _source(content, "V2") == "SINE(-8 30 1k)"
        nets = _nets(content)
        # the cold end of the source: a net held at the rest voltage of
        # the cathode
        assert nets[(128, 480)] == "gref"
        assert _two_pin_nets(content, "Rhold", "res") == ("k", "gref")
        assert _two_pin_nets(content, "Chold", "cap") == ("gref", "0")
        assert "Ugk=-8V" in content

    @pytest.mark.parametrize("topology", TOPOLOGIES)
    def test_it_starts_with_a_transient_run(
        self, tmp_path, topology: str,
    ) -> None:
        content = _follower(tmp_path, topology).read_text(encoding="utf-8")
        assert "!.tran 0 120m 100m" in content and ".dc" not in content
        assert re.findall(r"\{[a-z_0-9]+\}", content) == []

    def test_the_screen_of_a_pentode_is_held_against_the_cathode(
        self, tmp_path,
    ) -> None:
        content = _follower(tmp_path, TOPOLOGY_PENTODE, ug2=240.0).read_text(
            encoding="utf-8")
        assert _source(content, "V3") == "240"
        assert _nets(content)[(560, 480)] == "k"
        assert "Ug2k=240V" in content

    @pytest.mark.parametrize("bias, swing, expected", [
        (-8.0, 0.0, "SINE(-8 7 1k)"),       # as far as measured
        (None, 4.0, "SINE(-7.5 4 1k)"),     # the middle of the scan
    ])
    def test_the_operating_point_rule_is_the_one_of_the_other_stages(
        self, tmp_path, bias: Optional[float], swing: float, expected: str,
    ) -> None:
        content = _follower(tmp_path, TOPOLOGY_PENTODE, ug1_bias=bias,
                            half_swing=swing).read_text(encoding="utf-8")
        assert _source(content, "V2") == expected

    @pytest.mark.parametrize("topology", TOPOLOGIES)
    def test_loads_left_out_get_a_default(
        self, tmp_path, topology: str,
    ) -> None:
        parts = _symbols(_text(tmp_path, topology, CIRCUIT_CF))
        assert parts["Rk"]["Value"] == parts["Rl"]["Value"] == "10k"


@pytest.mark.ltspice
@requires_ltspice
class TestFollowerSchematicInLTspice:

    # Measured: within 0.4 % of the analysis. A grid source standing on
    # ground, a load without its capacitor or the cathode resistor of
    # another stage is tens of percent away.
    POWER_REL = 0.02
    REST_V = 1.0

    @staticmethod
    def _analysed(topology: str) -> Tuple[Dict, Dict]:
        quick = quick_pentode if topology == TOPOLOGY_PENTODE else quick_triode
        model, points = quick(TUBE_OF[topology])
        stage = FOLLOWER_STAGE[topology]
        engine = AmplifierEngine()
        engine.set_data(points, series_labels={}, srk=None,
                        is_triode=topology == TOPOLOGY_TRIODE,
                        series_models={0: model})
        result = engine.analyze(AmpParams(
            circuit=CIRCUIT_CF, ub=UB, cf_rk=stage["rk_k"],
            cf_rl=stage["rl_k"], ug1_bias=stage["bias"],
            half_swing=stage["swing"], ug2_filter=250.0,
            hd_method=HD_METHOD_DFT, series_id=0,
            sources=[SOURCE_MEASUREMENTS], pa_max=1000.0))
        source = result.per_source[SOURCE_MEASUREMENTS]
        assert source.dist is not None and source.follower is not None
        return source.dist, source.follower

    @pytest.mark.parametrize("topology", TOPOLOGIES)
    def test_it_is_wired(self, tmp_path, topology: str) -> None:
        netlist = _netlist(_follower(tmp_path, topology))
        _assert_wired(netlist)
        elements = _elements(netlist)
        tube = elements["X1"]
        # anode on the supply, the grid on its source, that source on
        # the held net and not on ground
        assert tube[0] == elements["V1"][0]
        assert elements["V2"][:2] == [tube[1], "gref"]
        assert tube[2] == "k"
        if topology == TOPOLOGY_PENTODE:
            assert elements["V3"][:2] == [tube[3], "k"]

    @pytest.mark.parametrize("topology", TOPOLOGIES)
    def test_output_and_rest_point(self, tmp_path, topology: str) -> None:
        folder = tmp_path
        stage = FOLLOWER_STAGE[topology]
        asc = _follower(
            folder, topology, ug1_bias=stage["bias"],
            half_swing=stage["swing"], cf_rk_ohm=f"{stage['rk_k']:g}k",
            cf_rl_ohm=f"{stage['rl_k']:g}k")
        fit_and_export_spice(
            str(folder / f"{TUBE_OF[topology]}.sub"), TUBE_OF[topology],
            _points(topology), topology=topology,
            model_type=MODEL_TYPE_KOREN)
        subprocess.run([LTSPICE_EXE, "-b", str(asc)],
                       capture_output=True, timeout=LTSPICE_TIMEOUT_S)
        raw = asc.with_suffix(".raw")
        assert raw.exists(), asc.with_suffix(".log").read_text(
            errors="replace")
        traces = parse_raw(str(raw))
        dist, follower = self._analysed(topology)
        signal_load = 1000.0 / (1.0 / stage["rk_k"] + 1.0 / stage["rl_k"])
        simulated = _fundamental_w(traces, "k", signal_load)
        analysed = dist["pout_fund_mw"] / 1000.0
        assert analysed > 0.02
        assert simulated == pytest.approx(analysed, rel=self.POWER_REL)
        # the held net is the rest voltage of the cathode
        assert float(np.mean(_volts(traces, "gref"))) == pytest.approx(
            follower["cathode_rest_v"], abs=self.REST_V)
        assert follower["cathode_rest_v"] > 20.0
        # the load behind its capacitor carries no rest current: it
        # swings about ground, not about the tens of volts of the cathode
        assert abs(float(np.mean(_volts(traces, "out")))) < (
            0.05 * follower["cathode_rest_v"])


@pytest.mark.ltspice
@requires_ltspice
class TestScreenResistorSchematicIsTheAnalysedStage:
    """The stage with its screen behind a dropping resistor, exported
    and run: the power the analysis computed for it — which is far from
    that of the stage with the screen straight on the supply."""

    # Class A, far from overload. The simulation plays a signal that
    # lasts, the power compared here is that of a burst: with a capacitor
    # on the screen of a single-ended stage the two part as the mean
    # screen current rises — by 0.2, 1.2, 3.1 and 6.4 % at 2, 3, 4 and
    # 5 V of drive; the other three cases stay within 0.4 %.
    BIAS, SWING = -7.0, 3.0
    POWER_REL = 0.03

    def _engine_power_w(self, circuit: str, **screen: object) -> float:
        model, points = quick_pentode(TUBE_OF[TOPOLOGY_PENTODE])
        engine = AmplifierEngine()
        engine.set_data(points, series_labels={}, srk=None, is_triode=False,
                        series_models={0: model})
        result = engine.analyze(AmpParams(
            circuit=circuit, ub=UB, ra=RA_OHM / 1000.0,
            ra_dc=RA_DC_OHM / 1000.0, pp_raa=RAA_OHM / 1000.0,
            pp_ra_dc=RA_DC_OHM / 1000.0, ug1_bias=self.BIAS,
            half_swing=self.SWING, ug2_filter=250.0,
            hd_method=HD_METHOD_DFT, series_id=0,
            sources=[SOURCE_MEASUREMENTS], pa_max=1000.0, **screen))
        dist = (result.pp_dist if circuit == CIRCUIT_PP
                else result.per_source[SOURCE_MEASUREMENTS].dist)
        assert dist is not None
        return dist["pout_fund_mw"] / 1000.0

    @pytest.mark.parametrize("bypassed", [False, True])
    @pytest.mark.parametrize("circuit", sorted(TRANSFORMER_CIRCUITS))
    def test_output_power(self, tmp_path, circuit: str,
                          bypassed: bool) -> None:
        traces, elements = _simulate(
            tmp_path, TOPOLOGY_PENTODE, circuit, ug1_bias=self.BIAS,
            half_swing=self.SWING, ug2=UB, screen_resistor_ohm=SCREEN_OHM,
            screen_bypass=bypassed)
        load = [n for n in elements["Rload"][:2] if n != "0"][0]
        simulated = _fundamental_w(traces, load, R_LOAD_OHM)
        analysed = self._engine_power_w(
            circuit, screen_resistor=SCREEN_OHM / 1000.0,
            screen_bypass=bypassed)
        assert analysed > 0.05
        assert simulated == pytest.approx(analysed, rel=self.POWER_REL)
        # a schematic without the resistor is another stage
        plain = self._engine_power_w(circuit)
        assert abs(plain / analysed - 1.0) > 5.0 * self.POWER_REL
