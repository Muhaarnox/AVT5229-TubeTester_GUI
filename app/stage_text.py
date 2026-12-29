"""An amplifier stage in words.

The text every printed document describes a stage with: the circuit,
its supply and load, the operating point, what the electrodes are tied
to. Distortion figures printed without it belong to no stage the reader
could name.

The words go through the translator handed in: a document has a language
of its own, independent from the language of the program.
"""

from typing import TYPE_CHECKING, Callable, Dict, List, Optional

from lm19.amplifier import SCREEN_RESISTOR_CIRCUITS, TRANSFORMER_CIRCUITS
from lm19.amplifier.constants import (
    BEYOND_SCAN_SHARE_MAX,
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE_XFMR,
    KEY_HD3_NOT_READ,
    SWEEP_FEW_LEVELS,
    SWEEP_SWING_HELD,
    THD_NOT_A_STAGE_PCT,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
)
from lm19.label_formats import ESTIMATE_MARK, NO_VALUE, as_set, significant
from lm19.constants import MW_PER_W, PERCENT

if TYPE_CHECKING:
    from lm19.amp_engine import AmpParams
    from lm19.optimizer import OptPoint

# ── module local constants ──
# What computed the harmonics and what it read them off: the method alone says
# nothing of the source, and a figure is shown with both.
METHOD_AND_SOURCE_KEYS: Dict[str, str] = {
    HD_METHOD_5POINT: "plot.Wl_method_5point",
    HD_METHOD_CHEBYSHEV: "plot.Wl_method_chebyshev",
    HD_METHOD_DFT: "plot.Wl_method_dft",
}
LIST_SEPARATOR_KEY = "report.List_sep"
# The load of a point of the optimizer, by the circuit it was computed for:
# that of the load field of the circuit, the anode load of a single tube for
# the others.
LOAD_NAME_KEYS: Dict[str, str] = {
    CIRCUIT_PP: "amp.opt_col_raa",
    CIRCUIT_CF: "amp.opt_col_rl",
}
# A field of the panel holds hundredths, of figures up to a thousand.
_FIELD_DECIMALS = 2
# An analysed drive below this share of the one set was held to the
# measured levels (one the analysis did not hold is the one set, to the
# last bit).
_HELD_SWING_SHARE = 1.0 - 1e-9

Translator = Callable[..., str]


def circuit_name(circuit: str, tr: Translator) -> str:
    """The name of a circuit in the language of the document; a circuit
    without a name stays visible as its code."""
    key = f"amp.circuit_{circuit}"
    text = tr(key)
    return text if text != key else circuit


def load_name(circuit: str, tr: Translator) -> str:
    """What the load of a point of the optimizer is called in ``circuit``:
    under the name of another circuit's load it is a figure of another
    stage."""
    return tr(LOAD_NAME_KEYS.get(circuit, "amp.opt_col_ra"))


def stage_load(params: "AmpParams") -> str:
    """The load of a stage as its circuit names it: every circuit has
    load fields of its own, and the anode load of a single tube printed
    for a pair or a follower is a figure of another stage."""
    if params.circuit == CIRCUIT_PP:
        return (f"Raa {as_set(params.pp_raa)} kΩ, "
                f"Rdc {as_set(params.pp_ra_dc)} kΩ")
    if params.circuit == CIRCUIT_CF:
        return (f"Rk {as_set(params.cf_rk)} kΩ, "
                f"Rl {as_set(params.cf_rl)} kΩ")
    if params.circuit == CIRCUIT_SE_XFMR:
        return f"Ra {as_set(params.ra)} kΩ, Rdc {as_set(params.ra_dc)} kΩ"
    return f"Ra {as_set(params.ra)} kΩ"


def dissipation_sign(point: "OptPoint", measured: str = "") -> str:
    """The sign before the anode power at rest of a point the optimizer
    offers: "about" where the tube rests past the scan of its curves,
    ``measured`` elsewhere. The limit is held against this figure, so a
    figure that was not measured says so wherever it is printed."""
    return ESTIMATE_MARK if point.rest_beyond_scan_v > 0 else measured


def under_the_signal(rest_mw: float, signal_mw: float, tr: Translator) -> str:
    """What an electrode of an offered point takes under the signal, where
    that is more than at rest: its limit is held against both, and a pair in
    class AB is hottest at work. Empty - it is hottest at rest."""
    return (tr("amp.opt_under_signal", watts=f"{signal_mw / MW_PER_W:.2f}")
            if signal_mw > rest_mw else "")


def _as_held(value: float) -> str:
    """A figure of an offered point as the field it goes into holds it."""
    return as_set(round(value, _FIELD_DECIMALS))


def point_text(point: "OptPoint", circuit: str, tr: Translator,
               separator: str = "  ") -> str:
    """Where a point the optimizer offers stands, by all it is given by and
    as closely as the fields of the panel hold it: rounded further, a bias of
    four hundredths read "-0.0 V", and the stage set by hand from the line was
    another one. One text for the status line, for the line of the point
    applied and for the box beside the cursor."""
    parts = [tr("amp.opt_point", ub=_as_held(point.ub),
                load=load_name(circuit, tr), ra=_as_held(point.ra),
                ug1=_as_held(point.ug1))]
    if point.half_swing > 0:
        parts.append(tr("amp.opt_point_swing", swing=_as_held(point.half_swing)))
    if point.ug2 > 0:
        parts.append(tr("amp.opt_point_ug2", ug2=_as_held(point.ug2)))
    # (a reversed screen winding is a negative tap: a winding like any other)
    if point.ul_tap:
        parts.append(f"{tr('amp.opt_col_ul_tap')}={point.ul_tap * PERCENT:.0f}%")
    if point.cathode_winding:
        parts.append(f"{tr('amp.opt_col_cathode')}={point.cathode_winding * PERCENT:.1f}%")
    return separator.join(parts)


def thd_of_a_point(point: "OptPoint", tr: Translator) -> str:
    """The mark after the distortion of a point whose third harmonic was not
    read (:func:`hd2_alone_mark`): the figure is the second one alone."""
    return "" if point.hd3 is not None else tr("amp.thd_hd2_only")


def point_figures(point: "OptPoint", circuit: str, tr: Translator) -> str:
    """What an offered point gives: its distortion and its power - of a
    follower the part of it Rl gets, beside a panel that names both."""
    return tr("amp.opt_point_figures_follower" if circuit == CIRCUIT_CF
              else "amp.opt_point_figures", thd=f"{point.thd:.2f}",
              hd2_only=thd_of_a_point(point, tr),
              pout=f"{point.pout_mw / MW_PER_W:.3f}")


def point_takes(point: "OptPoint", tr: Translator) -> str:
    """What an offered point costs its tube: the dissipation of the anode and
    of the screen that has one, at rest and under the signal where that is
    more, and the class it works in."""
    sign = dissipation_sign(point, "=")
    text = (tr("amp.opt_point_pa", sign=sign, watts=f"{point.pa_mw / MW_PER_W:.2f}")
            + under_the_signal(point.pa_mw, point.pa_signal_mw, tr))
    if point.pg2_mw > 0:
        text += ("  " + tr("amp.opt_point_pg2", sign=sign,
                           watts=f"{point.pg2_mw / MW_PER_W:.2f}")
                 + under_the_signal(point.pg2_mw, point.pg2_signal_mw, tr))
    return f"{text}  {tr('amp.opt_col_class')} {point.amp_class}"


def _drive(params: "AmpParams", tr: Translator,
           analysed_swing: Optional[float]) -> str:
    """The drive of the stage: the one set on the panel or, unset, the
    one the analysis took — said to be the choice of the analysis. A
    drive set beyond the measured levels is analysed at the widest they
    hold: then both, the figures being those of the smaller one."""
    if params.half_swing:
        if (analysed_swing
                and analysed_swing < params.half_swing * _HELD_SWING_SHARE):
            return tr("report.Stage_drive_held",
                      v=as_set(params.half_swing),
                      used=significant(analysed_swing))
        return tr("report.Stage_drive", v=as_set(params.half_swing))
    if analysed_swing:
        return tr("report.Stage_drive_auto", v=significant(analysed_swing))
    return tr("report.Stage_drive_unknown")


def _connections(params: "AmpParams", tr: Translator,
                 tube_b: str) -> List[str]:
    """What the electrodes of the stage are tied to besides the plain
    supply: transformer windings, a screen resistor, the second tube."""
    parts: List[str] = []
    if params.circuit in TRANSFORMER_CIRCUITS:
        if params.ul_tap:
            parts.append(tr("report.Stage_ul",
                            pct=as_set(params.ul_tap * PERCENT)))
        if params.cathode_winding:
            parts.append(tr("report.Stage_cathode",
                            pct=as_set(params.cathode_winding * PERCENT)))
    if params.circuit in SCREEN_RESISTOR_CIRCUITS and params.screen_resistor:
        key = ("report.Stage_screen_bypassed" if params.screen_bypass
               else "report.Stage_screen_resistor")
        parts.append(tr(key, r=as_set(params.screen_resistor),
                        supply=as_set(params.screen_supply or params.ub)))
    if params.circuit == CIRCUIT_PP:
        if params.pp_matched:
            parts.append(tr("report.Stage_pair_matched"))
        else:
            # a pair of two different tubes is never said to be made of
            # two alike, even when the second one has no name
            parts.append(tr("report.Stage_pair_tube_b",
                            tube=tube_b or NO_VALUE))
    return parts


def stage_lines(params: "AmpParams", tr: Translator, *,
                analysed_swing: Optional[float] = None,
                tube_b: str = "") -> List[str]:
    """The lines describing the stage ``params`` stand for.

    ``analysed_swing`` — the drive the analysis took where the panel
    sets none; ``tube_b`` — the name of the second tube of a pair made
    of two different ones.
    """
    separator = tr(LIST_SEPARATOR_KEY)
    point = [_drive(params, tr, analysed_swing)]
    if params.ug2_filter:
        point.append(f"Ug2 {as_set(params.ug2_filter)} V")
    point.extend(_connections(params, tr, tube_b))
    return [
        tr("report.Stage_circuit",
           circuit=circuit_name(params.circuit, tr),
           ub=as_set(params.ub), load=stage_load(params)),
        tr("report.Stage_point", bias=as_set(params.ug1_bias),
           parts=separator.join(point)),
    ]


def untrusted_reason(reason: str, tr: Translator) -> str:
    """Why the figures of a stage are not to be trusted, in words. The
    limits the texts name are those of the rule itself; a reason without
    a text stays visible as its code."""
    key = f"amp.untrusted_{reason}"
    text = tr(key, limit=f"{THD_NOT_A_STAGE_PCT:.0f}",
              share=f"{PERCENT * BEYOND_SCAN_SHARE_MAX:.0f}")
    return text if text != key else reason


def hd2_alone_mark(figures: Dict, tr: Translator,
                   key: str = KEY_HD3_NOT_READ) -> str:
    """What follows a THD that is the second harmonic alone — the third
    was not read (``key`` of ``figures``; ``KEY_HD3_NOT_READ_OPEN`` for
    the figure of a loop without its feedback): it must not pass for the
    whole of the distortion. It stands after the unit of the figure."""
    if not figures.get(key):
        return ""
    # the gap before it is the translation's: a language that sets the
    # mark in full-width brackets has none
    return tr("amp.thd_hd2_only")


def sweep_edge_mark(rows: List[Dict], row: Dict, axis: str,
                    tr: Translator) -> str:
    """What follows an extreme of a sweep (the least THD, the most power)
    standing on its first or last drawn row: the curve may go on past
    it — the swept range ends there, or the points beyond were left
    out — so it is no extreme found, only the end of what was drawn."""
    values = [other[axis] for other in rows]
    if values and row[axis] in (min(values), max(values)):
        return tr("amp.sweep_extreme_at_edge")
    return ""


def left_out_reason(reason: str, tr: Translator) -> str:
    """Why a sweep left a point out, in words (``LEFT_OUT_REASONS``): a
    swing the measured curves do not hold there, or hold with too few of
    them inside, else why its figures are not to be trusted."""
    if reason == SWEEP_SWING_HELD:
        return tr("amp.left_out_swing_held")
    if reason == SWEEP_FEW_LEVELS:
        return tr("plot.Wl_no_hd_sparse_data")
    return untrusted_reason(reason, tr)


def left_out_words(left_out: List[str], tr: Translator) -> str:
    """Why a sweep left its points out: each reason once, in words
    (:func:`left_out_reason`)."""
    return "; ".join(
        left_out_reason(reason, tr) for reason in sorted(set(left_out)))


def left_out_reasons(left_out: List[str], tr: Translator) -> str:
    """Why a load sweep kept no row."""
    return tr("msg.Ra_sweep_left_out", reasons=left_out_words(left_out, tr))
