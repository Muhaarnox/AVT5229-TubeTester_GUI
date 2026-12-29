"""The SPICE subcircuits of a Dempwolf Extended v2 model (``lm19.dempwolf``).

A triode has three pins (A G K), a pentode four (A G K G2):
  - Koren-style softplus normalized cathode emission
  - arctan-based current splitting (Ia / Ig2)
  - Optional secondary emission (sigma > 0)
  - Region-A correction for triodes (Va/sqrt(Kvb_t+Va^2)) and a cut-off
    bend that widens with the anode voltage (1/C + Kw*Va)
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, List

import numpy as np

from lm19.constants import TOPOLOGY_PENTODE
from lm19.spice_export._common import (
    GRID_DIODE_MODEL,
    SubcircuitFile,
    capacitors_of_a_triode,
    end_lines,
    end_of_a_pentode,
    fit_lines_of_a_pentode,
    fit_lines_of_a_triode,
    rest_of_the_params_of_a_pentode,
    rest_of_the_params_of_a_triode,
    title_lines,
    with_the_screen_lines,
)

if TYPE_CHECKING:
    from lm19.dempwolf import DempwolfModel
    from lm19.tube_params import DempwolfParams


def text_of(model: "DempwolfModel", file: SubcircuitFile) -> str:
    """The text of the ``.sub`` of the model."""
    if model.topology == TOPOLOGY_PENTODE:
        return _generate_dempwolf_pentode_subcircuit(file, model.dempwolf)
    return _generate_dempwolf_triode_subcircuit(file, model.dempwolf)


def _generate_dempwolf_pentode_subcircuit(
    file: SubcircuitFile, dp: "DempwolfParams",
) -> str:
    """Generate Dempwolf v2 pentode SPICE subcircuit text.

    Uses Koren-style normalized cathode emission for pentodes,
    arctan-based current splitting, and optional secondary emission.

    Pin order: Anode, Grid1, Cathode, Grid2 (A G K G2).
    """
    has_sec = dp.sigma > 0
    lines: List[str] = [
        *title_lines(file, "Dempwolf Extended v2 pentode model", file.caps),
        *fit_lines_of_a_pentode(file),
        ";",
        f";   mu    = {dp.mu:.4f}      ; amplification factor",
        f";   G     = {dp.G:.6e}  ; cathode emission scale",
        f";   gamma = {dp.gamma:.4f}      ; emission exponent",
        f";   C     = {dp.C:.4f}      ; softplus scale",
        f";   Gg    = {dp.Gg:.6e}  ; grid emission scale",
        f";   xi    = {dp.xi:.4f}      ; grid current exponent",
        f";   Cg    = {dp.Cg:.4f}      ; grid damping",
        f";   Kvb   = {dp.Kvb:.4f}     ; knee base voltage",
        f";   Kvb1  = {dp.Kvb1:.4f}     ; knee voltage slope",
        f";   Kn    = {dp.Kn:.4f}      ; knee exponent",
        f";   fg2   = {dp.fg2:.6f}    ; screen interception",
        f";   A     = {dp.A:.6e}  ; Durchgriff",
    ]
    if has_sec:
        lines += [
            f";   sigma = {dp.sigma:.4f}     ; sec. emission yield",
            f";   Ks    = {dp.Ks:.4f}      ; sec. emission shape",
            f";   lam   = {dp.lam:.4f}",
            f";   nu    = {dp.nu:.4f}",
            f";   w     = {dp.w:.4f}",
        ]
    lines += [
        ";",
        "; Ik = G * softplus(C*(1/mu + Vg1/Vg2))^gamma * (1 + A*Va)",
        "; alpha = (1-fg2) * (2/pi) * arctan((Va/Kvb_eff)^Kn)",
        "; Ia = Ik * alpha    (grid current handled by D3 diode)",
        "; Ig2 = Ik * (1 - alpha)",
        "; Pin order: Anode, Grid1, Cathode, Grid2",
        ";",
        f".SUBCKT {file.name} A G K G2",
        f"+ PARAMS: MU={dp.mu:.4f} G={dp.G:.6e} "
        f"GAMMA={dp.gamma:.4f} C={dp.C:.4f}",
        f"+ KVB={dp.Kvb:.4f} KVB1={dp.Kvb1:.4f} "
        f"KN={dp.Kn:.4f} FG2={dp.fg2:.6f} A={dp.A:.6e}",
        f"+ TWOPI={2.0 / np.pi:.10f}",
    ]
    if has_sec:
        lines.append(f"+ SIGMA={dp.sigma:.4f} KS={dp.Ks:.4f} "
                     f"LAM={dp.lam:.4f} NU={dp.nu:.4f} W={dp.w:.4f}")
    lines += [
        rest_of_the_params_of_a_pentode(file.caps, file.rgi()),
        "*",
        *_sources_of_a_pentode(has_sec),
        *end_of_a_pentode(file),
    ]
    return "\n".join(lines)


def _sources_of_a_pentode(has_sec: bool) -> List[str]:
    """The controlled sources: the cathode current (nodes 7, 8) shared out
    between the anode and the screen (nodes 10, 11)."""
    lines = [
        # E1: softplus cathode intermediate (Koren-style normalized)
        # softplus = (Vg2/C) * ln(1 + exp(C * (1/mu + Vg1/Vg2)))
        # MIN(...,700) mirrors Python EXP_ARGUMENT_MAX: exp overflow guard only —
        # unreachable for physical params, keeps LTspice finite on transients.
        "RE1 7 0 1MEG",
        "E1 7 0 VALUE=",
        "+{V(G2,K)/C*LOG(1+EXP(MIN("
        "C*(1/MU+V(G,K)/MAX(V(G2,K),0.01)),700)))}",
        # E2: cathode emission current Ik = G * E1^gamma * (1 + A*Va)
        "E2 8 0 VALUE=",
        "+{G*(PWR(MAX(V(7),0),GAMMA))*(1+A*MAX(V(A,K),0.01))}",
        "RE2 8 0 1MEG",
        # E4: effective Kvb = max(Kvb + Kvb1 * max(Vg2/mu + Vg1, 0), 0.1)
        "E4 10 0 VALUE=",
        "+{MAX(KVB+KVB1*MAX(V(G2,K)/MU+V(G,K),0),0.1)}",
        "RE4 10 0 1MEG",
        # E5: alpha = (1-fg2) * (2/pi) * arctan((Va/Kvb_eff)^Kn)
        "E5 11 0 VALUE=",
        "+{(1-FG2)*TWOPI*ATAN(PWR(MAX(V(A,K),0.01)/V(10),KN))}",
        "RE5 11 0 1MEG",
    ]
    # G1/G2: current splitting — Ia = Ik * alpha, Ig2 = Ik * (1 - alpha)
    if not has_sec:
        return lines + ["G1 A K VALUE={V(8)*V(11)}",
                        "G2 G2 K VALUE={V(8)*(1-V(11))}"]
    # Secondary emission: it leaves the anode and lands on the screen.
    # Vco = Vg2/lam - nu*Vg1 - w
    # x = max(1 - Va/Vco, 0)
    # Isec = sigma * Ik * (Va/Vg2) * x * exp(-Ks * x)
    x = "MAX(1-MAX(V(A,K),0.01)/V(12),0)"
    i_sec = ("SIGMA*V(8)*(MAX(V(A,K),0.01)/MAX(V(G2,K),0.01))"
             f"*{x}*EXP(-KS*{x})")
    return lines + [
        "E6 12 0 VALUE=",
        "+{MAX(V(G2,K)/LAM-NU*V(G,K)-W,0.01)}",
        "RE6 12 0 1MEG",
        "G1 A K VALUE=",
        f"+{{V(8)*V(11)-{i_sec}}}",
        "G2 G2 K VALUE=",
        f"+{{V(8)*(1-V(11))+{i_sec}}}",
    ]


def _generate_dempwolf_triode_subcircuit(
    file: SubcircuitFile, dp: "DempwolfParams",
) -> str:
    """Generate Dempwolf v2 triode SPICE subcircuit text.

    Pin order: Anode, Grid, Cathode.
    """
    dp = replace(dp, G=dp.G * file.per_anode)
    caps, rgi = file.caps_of_a_triode, file.rgi()
    # Vg_eff = Vg1 * Va / sqrt(Kvb_t + Va^2)  (Region A correction)
    # w  = 1/C + Kw * max(Va, 0)              (never zero: no division by it)
    # sp = w * ln(1 + exp((Va/mu + Vg_eff) / w))
    # Ia = G * max(sp, 0)^gamma
    # MIN(...,700) mirrors Python EXP_ARGUMENT_MAX (exp overflow guard only).
    width = "(1/C+KW*MAX(V(A,K),0))"
    return "\n".join([
        *title_lines(file, "Dempwolf Extended v2 triode model", caps),
        *fit_lines_of_a_triode(file),
        *with_the_screen_lines(file.per_anode),
        ";",
        f";   mu    = {dp.mu:.4f}",
        f";   G     = {dp.G:.6e}",
        f";   gamma = {dp.gamma:.4f}",
        f";   C     = {dp.C:.4f}",
        f";   Kvb_t = {dp.Kvb_t:.4f}",
        f";   Kw    = {dp.Kw:.6e}",
        ";",
        "; w  = 1/C + Kw*Va             (width of the cut-off bend, V)",
        "; sp = w * ln(1 + exp((Va/mu + Vg1)/w))",
        "; Ia = G * sp^gamma  (Region A: Vg1 scaled by Va/sqrt(Kvb_t+Va^2))",
        "; Pin order: Anode, Grid, Cathode",
        ";",
        f".SUBCKT {file.name} A G K",
        f"+ PARAMS: MU={dp.mu:.4f} G={dp.G:.6e} "
        f"GAMMA={dp.gamma:.4f} C={dp.C:.4f} "
        f"KVBT={dp.Kvb_t:.4f} KW={dp.Kw:.6e}",
        rest_of_the_params_of_a_triode(caps, rgi),
        "*",
        "E1 7 0 VALUE=",
        "+{LOG(1+EXP(MIN((V(A,K)/MU+V(G,K)*V(A,K)"
        f"/SQRT(KVBT+V(A,K)*V(A,K)))/{width},700)))*{width}}}",
        "RE1 7 0 1G",
        "G1 A K VALUE={G*(PWR(MAX(V(7),0),GAMMA))}",
        "RCP A K 1G",
        *capacitors_of_a_triode(caps),
        "*",
        f"R1 G 5 {{RGI}}    ; grid stopper ({rgi} ohm)",
        "D3 5 K DX",
        GRID_DIODE_MODEL,
        *end_lines(file),
    ])
