"""The SPICE subcircuit of a Koren model (``lm19.koren``).

A triode has three pins (A G K), a pentode four (A G K G2).
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, List

from lm19.constants import TOPOLOGY_PENTODE
from lm19.spice_export._common import (
    GRID_DIODE_MODEL,
    SubcircuitFile,
    capacitors_of_a_triode,
    end_lines,
    fit_lines_of_a_pentode,
    fit_lines_of_a_triode,
    rest_of_the_params_of_a_pentode,
    rest_of_the_params_of_a_triode,
    title_lines,
    with_the_screen_lines,
)

if TYPE_CHECKING:
    from lm19.tube_params import KorenParams
    from lm19.tube_sim import TubeModel

# The grid resistor of a pentode whose reference names none (rgi=0), ohms: its
# capacitances are there, and {RGI} is declared beside them. (The other
# subcircuits take ``DEFAULT_RGI_OHM`` for it.)
_DEFAULT_PENTODE_RGI_OHM = 1000


def text_of(model: "TubeModel", file: SubcircuitFile) -> str:
    """The text of the ``.sub`` of the model.

    Raises:
        RuntimeError: a pentode without ``kg2`` (its screen current was never
            fitted).
    """
    if model.topology != TOPOLOGY_PENTODE:
        return _generate_triode_subcircuit(file, model.koren)
    if model.koren.kg2 is None:
        raise RuntimeError(
            "Koren pentode model has no kg2 — screen current was "
            "never fitted, refusing to export a fabricated one")
    return _generate_pentode_subcircuit(file, model.koren)


def _generate_triode_subcircuit(file: SubcircuitFile, k: "KorenParams") -> str:
    """Generate triode SPICE subcircuit text (3-pin: A, G, K)."""
    k = replace(k, kg1=k.kg1 / file.per_anode)
    ref, caps = file.ref, file.caps_of_a_triode
    has_grid_resistor = ref is not None and bool(ref.rgi)
    lines = [
        *title_lines(file, "Koren triode model (Norman Koren, 1996)", caps),
        f"; Fit backend: {file.backend}",
        *fit_lines_of_a_triode(file),
        *with_the_screen_lines(file.per_anode),
        ";",
        f";   mu    = {k.mu:.4f}    ; amplification factor",
        f";   Ex    = {k.ex:.4f}    ; Ia exponent",
        f";   Kg1   = {k.kg1:.4f}   ; cathode current scale",
        f";   Kp    = {k.kp:.4f}   ; pinch-off parameter",
        f";   Kvb   = {k.kvb:.4f}   ; knee voltage factor (V^2)",
    ]
    if caps:
        lines += [
            ";",
            f";   Ccg   = {caps.ccg:.1f} pF  ; cathode-grid",
            f";   Cgp   = {caps.cgp:.2f} pF  ; grid-plate (Miller)",
            f";   Cpk   = {caps.ccp:.1f} pF  ; cathode-plate",
            f";   Rgi   = {ref.rgi}      ; grid current resistor",
        ]
    lines += [
        ";",
        "; E1 = (Ua/Kp) * ln(1 + exp(Kp * (1/mu + Ug1/sqrt(Kvb + Ua^2))))",
        "; Ia = 2 * E1^Ex / Kg1  [A]",
        "; Pin order: Anode, Grid, Cathode",
        ";",
        f".SUBCKT {file.name} A G K",
        f"+ PARAMS: MU={k.mu:.4f} EX={k.ex:.4f} KG1={k.kg1:.4f} "
        f"KP={k.kp:.4f} KVB={k.kvb:.4f}",
    ]
    if caps or has_grid_resistor:
        lines.append(rest_of_the_params_of_a_triode(caps, ref.rgi))
    lines += [
        "*",
        # MIN(...,700) mirrors Python EXP_ARGUMENT_MAX (exp overflow guard only).
        "E1 7 0 VALUE={V(A,K)/KP*LOG(1+EXP(MIN(KP*(1/MU+"
        "V(G,K)/SQRT(KVB+V(A,K)*V(A,K))),700)))}",
        "RE1 7 0 1G",
        "G1 A K VALUE={(PWR(V(7),EX)+PWRS(V(7),EX))/KG1}",
        "RCP A K 1G",
        *capacitors_of_a_triode(caps),
    ]
    if has_grid_resistor:
        lines += [
            "*",
            f"R1 G 5 {{RGI}}    ; grid stopper ({ref.rgi} ohm)",
            "D3 5 K DX         ; grid-cathode diode",
            GRID_DIODE_MODEL,
        ]
    return "\n".join(lines + end_lines(file))


def _whose_kg2(file: SubcircuitFile) -> str:
    """What the file says of a screen whose current nobody has read."""
    ref = file.ref
    known = ref is not None and ref.koren is not None and ref.koren.kg2
    return ("Kg2 is not fitted, no screen current was measured: "
            + (f"it is that of the reference. {ref.source}" if known else "a default"))


def _generate_pentode_subcircuit(file: SubcircuitFile, k: "KorenParams") -> str:
    """Generate pentode SPICE subcircuit text (4-pin: A, G, K, G2)."""
    ref, caps = file.ref, file.caps
    has_grid_resistor = ref is not None and bool(ref.rgi)
    lines: List[str] = [
        *title_lines(file, "Koren pentode model (Norman Koren, 1996)", caps),
        f"; Fit backend: {file.backend}",
        *fit_lines_of_a_pentode(file, without_screen=_whose_kg2(file)),
        ";",
        f";   mu    = {k.mu:.4f}    ; amplification factor",
        f";   Ex    = {k.ex:.4f}    ; Ia exponent",
        f";   Kg1   = {k.kg1:.4f}   ; plate current scale",
        f";   Kg2   = {k.kg2:.4f}   ; screen current scale",
        f";   Kp    = {k.kp:.4f}   ; pinch-off parameter",
        f";   Kvb   = {k.kvb:.4f}   ; knee voltage (V)",
    ]
    if caps:
        lines += [
            ";",
            f";   Ccg1  = {caps.ccg1:.1f} pF  ; cathode-grid1",
            f";   Ccg2  = {caps.ccg2:.1f} pF  ; cathode-grid2",
            f";   Cpg1  = {caps.cpg1:.2f} pF  ; grid1-plate",
            f";   Cg1g2 = {caps.cg1g2:.2f} pF  ; grid1-grid2",
            f";   Cpk   = {caps.ccp:.1f} pF  ; cathode-plate",
        ]
    lines += [
        ";",
        "; E1 = (Ug2/Kp) * ln(1 + exp(Kp * (1/mu + Ug1/Ug2)))",
        "; Ia = 2 * E1^Ex / Kg1 * arctan(Ua/Kvb)  [A]",
        "; Ig2 = (Ug1 + Ug2/mu)^Ex / Kg2  [A]",
        "; Pin order: Anode, Grid1, Cathode, Grid2",
        ";",
        f".SUBCKT {file.name} A G K G2",
        f"+ PARAMS: MU={k.mu:.4f} EX={k.ex:.4f} KG1={k.kg1:.4f} "
        f"KG2={k.kg2:.4f} KP={k.kp:.4f} KVB={k.kvb:.4f}",
    ]
    if caps or has_grid_resistor:
        lines.append(rest_of_the_params_of_a_pentode(
            caps, file.rgi(otherwise=_DEFAULT_PENTODE_RGI_OHM)))
    lines += [
        "*",
        "* E1: screen-grid controlled intermediate voltage",
        # MIN(...,700) mirrors Python EXP_ARGUMENT_MAX (exp overflow guard only).
        "E1 7 0 VALUE={V(G2,K)/KP*LOG(1+EXP(MIN("
        "(1/MU+V(G,K)/V(G2,K))*KP,700)))}",
        "RE1 7 0 1G",
        "*",
        "* G1: anode current with arctan knee",
        "G1 A K VALUE={(PWR(V(7),EX)+PWRS(V(7),EX))/KG1*ATAN(V(A,K)/KVB)}",
        "RCP A K 1G",
        "*",
        "* G2: screen current source",
        "G2 G2 K VALUE={(EXP(EX*(LOG((V(G2,K)/MU)+V(G,K)))))/KG2}",
        "R2 G2 K 1G",
    ]
    if caps:
        lines += [
            "*",
            f"C1 G K {{CCG1}}     ; cathode-grid1  ({caps.ccg1} pF)",
            f"C4 G2 K {{CCG2}}    ; cathode-grid2  ({caps.ccg2} pF)",
            f"C5 G2 G {{CG1G2}}   ; grid1-grid2    ({caps.cg1g2} pF)",
            f"C2 A G {{CPG1}}     ; grid1-plate    ({caps.cpg1} pF)",
            f"C3 A K {{CCP}}      ; cathode-plate  ({caps.ccp} pF)",
        ]
    if has_grid_resistor:
        lines += [
            "*",
            f"R1 G 5 {{RGI}}     ; grid stopper ({ref.rgi} ohm)",
            "D3 5 K DX          ; grid-cathode diode",
            GRID_DIODE_MODEL,
        ]
    return "\n".join(lines + end_lines(file))
