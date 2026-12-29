"""The SPICE subcircuit of a Reefman (Derk / DerkE) model (``lm19.reefman``).

Compatible with the TubeLib.inc convention: all splitting factors and
derived constants are pre-computed in Python and emitted as .PARAM
values, so the resulting subcircuit needs no symbolic helper macros.

Variants supported (driven by ``rp.type``):
  - ``PenthodeD``     — basic Derk pentode
  - ``PenthodeDE``    — Derk-E (exponential splitting)
  - ``PenthodeVD``    — Derk variable-mu
  - ``PenthodeVDE``   — Derk-E variable-mu
  - ``BTetrodeD``     — beam tetrode with secondary emission
  - ``BTetrodeDE``    — Derk-E beam tetrode with secondary emission

Pin order: Anode, Grid1, Cathode, Grid2 (A G K G2).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List

from lm19.spice_export._common import (
    SubcircuitFile,
    end_of_a_pentode,
    fit_lines_of_a_pentode,
    rest_of_the_params_of_a_pentode,
    title_lines,
)
from lm19.tube_params import REEFMAN_BEAM, REEFMAN_EXPONENTIAL, REEFMAN_VARIABLE_MU

if TYPE_CHECKING:
    from lm19.reefman import ReefmanModel
    from lm19.tube_params import ReefmanParams


def text_of(model: "ReefmanModel", file: SubcircuitFile) -> str:
    """The text of the ``.sub`` of the model."""
    return _generate_reefman_subcircuit(file, model.reefman)


def _generate_reefman_subcircuit(file: SubcircuitFile, rp: "ReefmanParams") -> str:
    """Generate Reefman (Derk/DerkE) SPICE subcircuit text.

    Compatible with TubeLib.inc format. All splitting parameters
    are precomputed and passed as SPICE .PARAM values.

    Pin order: Anode, Grid1, Cathode, Grid2 (A G K G2).
    """
    # Derived SPICE parameters (precomputed, as in TubeLib.inc)
    alpha = 1.0 - (rp.kg1 / rp.kg2) * (1.0 + rp.als)
    ookg1_m_ookg2 = 1.0 / rp.kg1 - 1.0 / rp.kg2
    aokg1 = rp.A / rp.kg1
    alkg1_p_alskg2 = alpha / rp.kg1 + rp.als / rp.kg2

    is_de = rp.type in REEFMAN_EXPONENTIAL
    is_bt = rp.type in REEFMAN_BEAM
    is_vmu = rp.type in REEFMAN_VARIABLE_MU

    lines: List[str] = [
        *title_lines(
            file, f"Reefman {'DerkE' if is_de else 'Derk'} model ({rp.type})", file.caps),
        *fit_lines_of_a_pentode(file),
        ";",
        f";   MU    = {rp.mu:.4f}",
        f";   EX    = {rp.ex:.4f}",
        f";   Kg1   = {rp.kg1:.4f}",
        f";   Kg2   = {rp.kg2:.4f}",
        f";   KP    = {rp.kp:.4f}",
        f";   KVB   = {rp.kvb:.4f}",
        f";   als   = {rp.als:.4f}    ; alpha_s",
        f";   be    = {rp.be:.6f}    ; beta",
        f";   A     = {rp.A:.6e}    ; Durchgriff",
    ]
    if is_bt:
        lines += [
            f";   Sc    = {rp.Sc:.4e}    ; secondary emission",
            f";   ap    = {rp.ap:.4f}",
            f";   w     = {rp.w:.2f}",
            f";   nu    = {rp.nu:.4f}",
            f";   lam   = {rp.lam:.4f}",
        ]
    if is_vmu:
        lines += [
            f";   MUb   = {rp.mu_b:.4f}    ; variable-mu section B",
            f";   EXb   = {rp.ex_b:.4f}",
            f";   svar  = {rp.svar:.4f}",
        ]
    lines += [
        ";",
        f"; Derived: alpha = {alpha:.6f}",
        f";   Ookg1mOokG2   = {ookg1_m_ookg2:.6e}",
        f";   Aokg1         = {aokg1:.6e}",
        f";   alkg1palskg2  = {alkg1_p_alskg2:.6e}",
        ";",
        "; Splitting: DerkE — f(Va) = exp(-(be*Va)^1.5)" if is_de
        else "; Splitting: Derk  — f(Va) = 1 / (1 + be*Va)",
        "; Ia = Ip * (Ookg1mOokG2 + Aokg1*Va - alkg1palskg2*f(Va))",
        "; Ig2 = Ip/Kg2 * (1 + als*f(Va))",
        "; Pin order: Anode, Grid1, Cathode, Grid2",
        ";",
        f".SUBCKT {file.name} A G K G2",
        f"+ PARAMS: MU={rp.mu:.4f} EX={rp.ex:.4f} KG1={rp.kg1:.4f} "
        f"KG2={rp.kg2:.4f} KP={rp.kp:.4f} KVB={rp.kvb:.4f}",
        f"+ Ookg1mOokG2={ookg1_m_ookg2:.6e} Aokg1={aokg1:.6e} "
        f"alkg1palskg2={alkg1_p_alskg2:.6e} be={rp.be:.6f} als={rp.als:.6f}",
    ]
    if is_bt:
        lines.append(f"+ Sc={rp.Sc:.4e} ap={rp.ap:.6f} w={rp.w:.4f} "
                     f"nu={rp.nu:.4f} lam={rp.lam:.4f}")
    if is_vmu:
        lines.append(f"+ MUb={rp.mu_b:.4f} EXb={rp.ex_b:.4f} svar={rp.svar:.4f}")
    lines += [
        rest_of_the_params_of_a_pentode(file.caps, file.rgi()),
        "*",
        *_sources(is_de, is_bt, is_vmu),
        *end_of_a_pentode(file),
    ]
    return "\n".join(lines)


def _sources(is_de: bool, is_bt: bool, is_vmu: bool) -> List[str]:
    """The controlled sources: the cathode current Ip shared out between the
    anode and the screen by the function f(Va) of the variant."""
    by_f = "*Exp(-be*V(A,K)*SQRT(be*V(A,K)))" if is_de else "/(1+be*V(A,K))"
    by_f_spaced = by_f.replace("1+be", "1 + be")
    lines = [
        # E1: cathode current intermediate voltage
        # MIN(...,700) mirrors Python EXP_ARGUMENT_MAX (exp overflow guard only).
        "RE1 7 0 1MEG",
        "E1 7 0 VALUE=",
        "+{V(G2,K)/KP*LOG(1+EXP(MIN(KP*(1/MU"
        "+V(G,K)/SQRT(KVB+V(G2,K)*V(G2,K))),700)))}",
    ]
    ip = "0.5*(PWR(V(7),EX)+PWRS(V(7),EX))"
    if is_vmu:
        # Two sections of the cathode; what they pass together is in node 9.
        lines += [
            "RE11 17 0 1MEG",
            "E11 17 0 VALUE=",
            "+{V(G2,K)/KP*LOG(1+EXP(MIN(KP*(1/MUb"
            "+V(G,K)/SQRT(KVB+V(G2,K)*V(G2,K))),700)))}",
            "E20 9 0 VALUE = "
            "{(1-svar)*0.5*(PWR(V(7),EX)+PWRS(V(7),EX))"
            "+ svar*0.5*(PWR(V(17),EXb)+PWRS(V(17),EXb))}",
        ]
        ip = "V(9)"
    # E2: splitting factor
    lines.append("E2 8 0 VALUE = {Ookg1mOokG2 + Aokg1*V(A,K)"
                 f" - alkg1palskg2{by_f_spaced}}}")
    if not is_bt:
        return lines + [f"G1 A K VALUE = {{{ip}*V(8)}}",
                        f"G2 G2 K VALUE = {{{ip}/KG2*(1+als{by_f})}}"]
    # Theory.pdf eq. (43)/(45): secondary emission arrives at the
    # screen (+Ip*Psec, node 9). NB TubeLib.inc omits this term in its
    # G2 sources (library diverges from the paper) — LM19 follows the
    # paper, keeping Ia+Ig2 independent of Sc. (A beam tetrode never has a
    # variable mu: node 9 is one or the other.)
    return lines + [
        "E3 9 0 VALUE = "
        "{Sc/kG2*V(A,K)*(1+tanh(-ap*(V(A,K)-V(G2,K)/lam+w+nu*V(G,K))))}",
        f"G1 A K VALUE = {{{ip}*(V(8)-V(9))}}",
        f"G2 G2 K VALUE = {{{ip}/KG2*(1+als{by_f})+{ip}*V(9)}}",
    ]
