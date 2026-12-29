"""HTML formatting for amplifier source results.

Pure formatter: no widget is asked or built. Takes a ``SourceResult`` plus
``pa_max`` / ``circuit`` / ``ug2_filter`` and emits the localized HTML
fragment shown in the Amplifier tab's results panel. Lives outside
``AmplifierTab`` so the format can be unit-tested in isolation and
reused outside the tab class. The text of a pair and of several sources
beside each other is put together of the same lines (``amp_results_text``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Mapping, Optional, Tuple

from i18n_setup import t
from lm19.analysis import zone_centre
from lm19.amp_engine import (
    SOURCE_MEASUREMENTS,
    ENGINE_ERR_PP_NO_TUBE_B,
    ENGINE_ERR_PP_SCREENS_APART,
    VIEW_ERR_NEEDS_UG2,
    VIEW_ERR_NO_DATA,
    WARN_FIGURES_NOT_TO_TRUST,
    LoadSweep,
    SourceResult,
    bias_resistor_ohm,
    model_source_label,
)
from lm19.constants import MW_PER_W, PERCENT
from lm19.label_formats import (
    AT_LEAST_MARK, AT_MOST_MARK, ESTIMATE_MARK, NO_VALUE, as_set, significant, warned,
    watts_text,
)
from app.ui_theme import (
    AMP_WARNING_HTML_COLOR,
    COLOR_LEVEL_BAD_TEXT,
    COLOR_MUTED_TEXT,
    HEADROOM_GOOD_MIN,
    HEADROOM_WARN_MIN,
    PA_RATIO_GOOD_MAX,
    PA_RATIO_WARN_MAX,
    THD_GOOD_MAX,
    THD_WARN_MAX,
    level_color_high_good,
    level_color_low_good,
)
from app.stage_text import hd2_alone_mark, left_out_words, untrusted_reason
from lm19.amplifier.constants import (
    HD_METHOD_5POINT,
    HD_METHOD_AUTO,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_CHEBYSHEV_MODEL_PP,
    HD_METHOD_CHEBYSHEV_PP,
    HD_METHOD_DFT,
    HD_METHOD_DFT_PP,
    IMD_A1_FRACTION,
    IMD_A2_FRACTION,
    IMD_F1_HZ,
    IMD_F2_HZ,
    IMD_METHOD_MODEL,
    IMD_MIN_CROSSINGS,
    KEY_HD3_NOT_READ_OPEN,
    LIMIT_CUTOFF,
    MIN_SWEEP_SWING_V,
    NFB_METHOD_MODEL,
    SRK_CHECK_DIVERGENCE,
    SRK_CHECK_OK,
)
from lm19.amplifier.distortion import KEY_IQ_TUBE_B, KEY_PA_AVG_TUBE_B
from lm19.amplifier.stage_params import KEY_GM_ONE_SIDED, KEY_RA_UNRESOLVED

if TYPE_CHECKING:
    from lm19.amp_engine import AnalysisResult
    from lm19.optimizer import OptimizerResult, OptPoint

# ── module local constants ──
HD45_DISPLAY_THRESHOLD_PCT = 0.1   # show HD4/HD5 in text if above this
MW_DECIMALS = 2                    # decimal places for a power in mW
# A Chebyshev fit of fewer harmonics than this says so: the data were too few.
_CHEBYSHEV_HARMONICS = 9
# The mean current under signal is shown once it leaves the rest
# current by this share of it: a curved characteristic rectifies, and
# below this the two read the same.
MEAN_SHIFT_SHOWN_SHARE = 0.005
# No stage delivers more than it draws. An efficiency above this is not a
# figure of the stage but a sign that the analysis left what the data
# cover (an operating point at cut-off on a screen level too low): it is
# not shown, and the line says why.
ETA_PHYSICAL_LIMIT_PCT = 100.0
# The name a method is shown under; the pair variants of a method carry
# the name of the method (that the figures are those of a pair is said
# by the panel they stand in).
METHOD_LABEL_KEYS = {
    HD_METHOD_AUTO: "amp.hd_auto",
    HD_METHOD_5POINT: "amp.hd_5point",
    HD_METHOD_CHEBYSHEV: "amp.hd_chebyshev",
    HD_METHOD_CHEBYSHEV_PP: "amp.hd_chebyshev",
    HD_METHOD_CHEBYSHEV_MODEL_PP: "amp.hd_chebyshev",
    HD_METHOD_DFT: "amp.hd_dft",
    HD_METHOD_DFT_PP: "amp.hd_dft",
}


# What the panel says of a stage that was not analysed at all, by the error
# of the analysis (one of ``ANALYSIS_ERRORS``; the missing screen voltage is
# asked for in a dialog first, and this is said where none was given).
ANALYSIS_ERROR_KEYS = {
    VIEW_ERR_NO_DATA: "amp.no_data",
    VIEW_ERR_NEEDS_UG2: "amp.Needs_Ug2_cancelled",
    ENGINE_ERR_PP_NO_TUBE_B: "amp.pp_no_tube_b",
    ENGINE_ERR_PP_SCREENS_APART: "amp.pp_screens_apart",
}


# Decimals of HD2: a pair cancels it down to hundredths of a per cent.
_HD2_DECIMALS_SINGLE = 1
HD2_DECIMALS_PAIR = 2


def muted(text: str) -> str:
    """A line beside the figures: how they came about, why there are none."""
    return f"<span style='color:{COLOR_MUTED_TEXT}'>{text}</span>"


def source_label(source: str, reference_tubes: Optional[Mapping[str, str]] = None) -> str:
    """What figures were computed on, as the interface names it: the
    measured curves, a model fitted to them, named by its type, or a model
    of the reference, named by its type and its tube
    (``AnalysisResult.reference_tubes``)."""
    if source == SOURCE_MEASUREMENTS:
        return t("amp.source_measurements")
    return model_source_label(source, (reference_tubes or {}).get(source, ""))


def _format_method_tag(stage: dict) -> str:
    """How gm and ra of the stage were obtained, and whether the S/R/K
    measured at its rest point agree with them."""
    method = stage.get("method", "numerical")
    key = f"amp.method_tag_{method}"
    text = t(key)
    # a way of obtaining the figures without a name stays visible
    tag = text if text != key else f"[{method}]"
    srk_check = stage.get("srk_check")
    if srk_check == SRK_CHECK_OK:
        return f"{tag} {t('amp.method_srk_ok')}"
    if srk_check == SRK_CHECK_DIVERGENCE:
        pct = stage.get("srk_divergence_pct", 0)
        return f"{tag} {t('amp.method_srk_divergence', pct=f'{pct:.0f}')}"
    return tag


def srk_beside_lines(sr: SourceResult, which: str = "") -> List[str]:
    """S and the internal resistance of the tube at the rest point of the
    stage, computed, and beside them the ones measured there. Nothing where
    the two were not compared: nothing was measured at that point, or the
    figures of the stage are the measured ones themselves (the tag of the
    gain says so). ``which`` — the tube, of a pair made of two."""
    if sr.srk is None or not sr.stage or sr.stage.get("srk_check") is None:
        return []
    tube = sr.stage["tube"]
    ua, ug1 = zone_centre(sr.srk.zone)
    # (measured curves cannot tell an internal resistance above a limit, and
    # those of one side of the point alone give a slope that is an estimate)
    at_least = AT_LEAST_MARK if sr.stage.get(KEY_RA_UNRESOLVED) else ""
    about = ESTIMATE_MARK if sr.stage.get(KEY_GM_ONE_SIDED) else ""
    return [t("amp.srk_beside_line", which=f" {which}" if which else "",
              s=about + significant(tube["gm"]), r=at_least + significant(tube["ra"]),
              ua=as_set(ua), ug1=as_set(ug1),
              s_measured=significant(sr.srk.s), r_measured=significant(sr.srk.r))]


def method_label(method: str) -> str:
    """The name of an HD method for the user; a method without a name
    stays visible as its code."""
    key = METHOD_LABEL_KEYS.get(method)
    return t(key) if key else method


def drive_limit_text(limit: str) -> str:
    """What limits the drive (one of ``DRIVE_LIMITS``), in words; a
    limit without a text stays visible as its code."""
    key = f"amp.limit_{limit}"
    text = t(key)
    return text if text != key else limit


def pair_drive_limit_lines(headroom: Optional[dict]) -> List[str]:
    """How far a pair can be driven. The limit of a pair is on the
    positive side alone: the tube driven to cut-off on the negative one
    is the partner of the tube that carries the signal there, so the
    smaller of the two sides — the headroom of ONE tube — would stand
    below the drive the pair is computed at. Where a tube does cut off,
    that drive is where class A ends."""
    if not headroom:
        return []
    lines = [t("amp.pp_drive_limit_line",
               swing=f"{headroom['swing_pos']:.1f}",
               reason=drive_limit_text(headroom["clip_pos"]))]
    if headroom["clip_neg"] == LIMIT_CUTOFF:
        lines.append(t("amp.pp_class_a_reach_line",
                       swing=f"{headroom['swing_neg']:.1f}"))
    return lines


def dissipation_text(watts: float) -> str:
    """A dissipation, W, for a line that gives it against its limit: a small
    tube is rated in hundredths (an ECC82 2.75)."""
    return f"{watts:.2f}"


def dissipation_limit_text(watts: float) -> str:
    """The limit such a line gives, as the card states it."""
    return f"{watts:.4g}"


def pair_dissipation_line(dist: dict, supply_v: float, winding_kohm: float,
                          pa_max: float) -> Optional[str]:
    """Anode dissipation of ONE tube of a pair against its limit: at
    rest (rest current at the anode voltage it leaves on the winding)
    and, where the method went over the cycle, under the signal.
    ``None`` when the figures carry no rest current of a tube."""
    rest_ma = dist.get("iq_per_tube")
    if rest_ma is None:
        return None
    rest_w = _rest_dissipation_w(rest_ma, supply_v, winding_kohm)
    signal_mw = dist.get("pa_avg_mw")
    worst_w = rest_w if signal_mw is None else max(
        rest_w, signal_mw / MW_PER_W)
    if signal_mw is not None:
        text = t("amp.pp_pa_a_signal_line" if dist.get(KEY_IQ_TUBE_B) is not None
                 else "amp.pp_pa_signal_line", pa=dissipation_text(rest_w),
                 avg=dissipation_text(signal_mw / MW_PER_W),
                 max_pa=dissipation_limit_text(pa_max))
    else:
        text = t("amp.pp_pa_rest_line", pa=dissipation_text(rest_w),
                 max_pa=dissipation_limit_text(pa_max))
    return _pa_coloured(text, worst_w, pa_max)


def tube_b_dissipation_line(dist: dict, supply_v: float,
                            winding_kohm: float,
                            pa_max: float) -> Optional[str]:
    """Anode dissipation of tube B of a pair of two different tubes, at
    its own rest point; ``None`` for a pair of one tube. B may stand
    nearer its limit than A — and was not shown at all."""
    rest_ma = dist.get(KEY_IQ_TUBE_B)
    if rest_ma is None:
        return None
    rest_w = _rest_dissipation_w(rest_ma, supply_v, winding_kohm)
    signal_w = dist[KEY_PA_AVG_TUBE_B] / MW_PER_W
    return _pa_coloured(t("amp.pp_pa_b_signal_line", pa=dissipation_text(rest_w),
                          avg=dissipation_text(signal_w),
                          max_pa=dissipation_limit_text(pa_max)),
                        max(rest_w, signal_w), pa_max)


def pair_screen_line(*tubes: Tuple[Optional[float], Optional[float], float]) -> Optional[str]:
    """Screen dissipation of a pair: of its one tube, or of that of two
    different ones with the least to spare, each by its own card. ``tubes`` —
    what the screen of each takes at rest and under the signal, mW, and its
    limit, W (0 — the card gives none)."""
    read = [(rest or 0.0, signal, limit) for rest, signal, limit in tubes if rest or signal]
    if not read:
        return None
    each_has_a_limit = all(limit > 0 for _rest, _signal, limit in read)

    def taken(tube: Tuple[float, Optional[float], float]) -> float:
        most = max(tube[0], tube[1] or 0.0)
        return most / tube[2] if each_has_a_limit else most

    rest, signal, limit = max(read, key=taken)
    return t("amp.pp_screen_line") + screen_dissipation_text(rest, limit, signal)


def screen_dissipation_text(pg2_mw: float, pg2_max: float,
                            signal_mw: Optional[float] = None) -> str:
    """A screen dissipation at rest and averaged over the signal, coloured by
    the larger of the two and beside its limit as that of the anode is: of a
    tube it is the electrode with the least to spare. Driven to the knee, a
    screen that takes nothing at rest takes most of the current."""
    watts = pg2_mw / MW_PER_W
    text = t("amp.pg2_value", pg2=dissipation_text(watts))
    if signal_mw is not None:
        under_signal = signal_mw / MW_PER_W
        text += " " + t("amp.pg2_signal_note", pg2=dissipation_text(under_signal))
        watts = max(watts, under_signal)
    if pg2_max <= 0:
        return text
    return (_pa_coloured(text, watts, pg2_max)
            + f" / {t('amp.pa_max_line', max_pa=dissipation_limit_text(pg2_max))}")


def _rest_dissipation_w(rest_ma: float, supply_v: float,
                        winding_kohm: float) -> float:
    """Anode dissipation at rest: the rest current at the anode voltage
    it leaves on the winding."""
    return (supply_v - rest_ma * winding_kohm) * rest_ma / MW_PER_W


def _pa_coloured(text: str, worst_w: float, pa_max: float) -> str:
    color = level_color_low_good(
        worst_w / pa_max if pa_max > 0 else 0.0,
        PA_RATIO_GOOD_MAX, PA_RATIO_WARN_MAX)
    return f"<span style='color:{color}'>{text}</span>"


def warning_text(w: dict) -> str:
    """Translate one SourceResult.warnings entry to localized text.

    Unknown codes fall back to the raw code string — a new engine code
    without an i18n key must stay visible, not vanish (failure-visibility).
    """
    code = w.get("code", "")
    params = {k: as_set(v) if isinstance(v, float) else v
              for k, v in w.items() if k != "code"}
    if code == WARN_FIGURES_NOT_TO_TRUST:
        params["reason"] = untrusted_reason_text(w.get("reason", ""))
    # a method and a source are named as the interface names them
    if "method" in params:
        params["method"] = method_label(str(params["method"]))
    if "source" in params:
        params["source"] = source_label(str(params["source"]))
    key = f"amp.warn_{code}"
    translated = t(key, **params)
    return translated if translated != key else code


def untrusted_reason_text(reason: str) -> str:
    """Why the figures are not to be trusted, in words — the text every
    document says it with (``stage_text.untrusted_reason``)."""
    return untrusted_reason(reason, t)


def format_warnings_html(warnings: List[dict]) -> List[str]:
    """Render SourceResult.warnings as ⚠ lines for the results panel.

    "These figures are not to be trusted" stands first and in the
    colour of a failure: the figures below it are shown all the same.
    """
    untrusted = [w for w in warnings
                 if w.get("code") == WARN_FIGURES_NOT_TO_TRUST]
    lines = [
        f'<span style="color:{COLOR_LEVEL_BAD_TEXT}"><b>'
        f"{warned(warning_text(w))}</b></span>"
        for w in untrusted
    ]
    lines.extend(
        f'<span style="color:{AMP_WARNING_HTML_COLOR}">'
        f"{warned(warning_text(w))}</span>"
        for w in warnings if w not in untrusted
    )
    return lines


def windings_lines(windings: Optional[dict],
                   stage: Optional[dict] = None) -> List[str]:
    """Result lines for a stage tied to transformer windings
    (``SourceResult.windings``); empty for a plain stage.

    Says what whoever builds the stage has to know beyond THD and
    power: which load the tube really works into, what the driver has
    to deliver against how little of it reaches the grid, and how far
    the cathode and the screen move.
    """
    if not windings:
        return []
    lines = [t(
        "amp.windings_line",
        tap=f"{PERCENT * windings['screen_tap']:.0f}",
        cathode=f"{PERCENT * windings['cathode_winding']:.1f}",
        beta=f"{windings['beta']:.3f}",
        kappa=f"{windings['kappa']:.3f}",
    )]
    load = t("amp.windings_load_line",
             tube=f"{windings['load_tube_kohm']:.2f}",
             anode=f"{windings['load_anode_kohm']:.2f}")
    if stage and stage.get("ra") is not None:
        load += "  " + t("amp.windings_ri", ri=f"{stage['ra']:.2f}")
    lines.append(load)
    if "drive_pos_v" not in windings:
        return lines
    lines.append(t(
        "amp.windings_drive_line",
        lo=f"{windings['drive_neg_v']:+.1f}",
        hi=f"{windings['drive_pos_v']:+.1f}",
        gklo=f"{windings['ugk_neg_v']:+.1f}",
        gkhi=f"{windings['ugk_pos_v']:+.1f}",
    ))
    if windings["beta"] != 0.0:
        lines.append(t(
            "amp.windings_cathode_line",
            lo=f"{windings['cathode_neg_v']:+.1f}",
            hi=f"{windings['cathode_pos_v']:+.1f}",
        ))
    if windings["kappa"] != 0.0:
        lines.append(t(
            "amp.windings_screen_line",
            lo=f"{windings['ug2k_min_v']:.0f}",
            hi=f"{windings['ug2k_max_v']:.0f}",
            rest=f"{windings['ug2k_rest_v']:.0f}",
        ))
    return lines


def screen_feed_lines(feed: Optional[dict]) -> List[str]:
    """Result lines for a screen fed through a series resistor
    (``SourceResult.screen_feed``); empty without one.

    Says where the screen really stands — it is no longer the voltage
    the tube was measured at — and what the resistor has to take; under
    signal, how far the screen moves (no capacitor). With a capacitor
    the numbers of the analysis keep the screen at rest, which is said,
    and next to them stands the state a sustained signal settles the
    screen in: where, with what current, and — when computed — the
    distortion and the power there, labelled with their method.
    """
    if not feed:
        return []
    mode = t("amp.screen_feed_bypassed" if feed["bypassed"]
             else "amp.screen_feed_unbypassed")
    lines = [t(
        "amp.screen_feed_line",
        supply=f"{feed['supply_v']:.0f}",
        r=f"{feed['resistor_kohm']:g}",
        mode=mode,
        rest=f"{feed['screen_rest_v']:.0f}",
        ig2=f"{feed['ig2_rest_ma']:.2f}",
        drop=f"{feed['drop_rest_v']:.1f}",
        p=f"{feed['resistor_rest_mw']:.0f}",
    )]
    if "ig2_mean_ma" not in feed:
        return lines
    if not feed["bypassed"]:
        lines.append(t(
            "amp.screen_feed_signal_line",
            lo=f"{feed['screen_min_v']:.0f}",
            hi=f"{feed['screen_max_v']:.0f}",
            ig2=f"{feed['ig2_mean_ma']:.2f}",
            p=f"{feed['resistor_signal_mw']:.0f}",
        ))
        return lines
    lines.append(t("amp.screen_feed_held_line"))
    if feed.get("settled_unsolved"):
        lines.append(t("amp.screen_feed_settled_unsolved"))
        return lines
    settled = t(
        "amp.screen_feed_settled_line",
        screen=f"{feed['settled_screen_v']:.0f}",
        shift=f"{-feed['sag_v']:+.1f}",
        ig2=f"{feed['settled_ig2_mean_ma']:.2f}",
        p=f"{feed['resistor_signal_mw']:.0f}",
    )
    if "settled_thd" in feed:
        settled += " " + t(
            "amp.screen_feed_settled_numbers",
            thd=f"{feed['settled_thd']:.2f}",
            pout=watts_text(feed["settled_pout_mw"]),
            method=method_label(feed["settled_method"]),
        )
    lines.append(settled)
    return lines


def follower_lines(follower: Optional[dict],
                   dist: Optional[dict] = None) -> List[str]:
    """Result lines for a cathode follower (``SourceResult.follower``);
    empty for any other stage.

    The bias and the working points of a follower are grid-to-cathode;
    the circuit around it lives against ground. These lines give the
    voltages against ground: where the cathode and the grid stand at
    rest, and what the drive turns into at the output.

    The power figures of the stage (``dist``) are those of its whole
    signal load, Rk and Rl side by side. With an external load the last
    line gives what Rl itself receives.
    """
    if not follower:
        return []
    return _follower_voltage_lines(follower) + _follower_power_lines(
        follower, dist)


def _follower_power_lines(follower: dict,
                          dist: Optional[dict]) -> List[str]:
    share = follower.get("load_share")
    if not share or not dist or dist.get("insufficient_signal"):
        return []
    fields = dict(pout=f"{dist['pout_mw'] * share:.{MW_DECIMALS}f}",
                  share=f"{share * PERCENT:.0f}")
    p1 = dist.get("pout_fund_mw")
    if p1 is None:
        return [t("amp.follower_power_line", **fields)]
    return [t("amp.follower_power_p1_line",
              p1=f"{p1 * share:.{MW_DECIMALS}f}", **fields)]


def _follower_voltage_lines(follower: dict) -> List[str]:
    lines = [
        t("amp.follower_load_line",
          rk=f"{follower['load_dc_kohm']:.2f}",
          rac=f"{follower['load_ac_kohm']:.2f}"),
        t("amp.follower_rest_line",
          uk=f"{follower['cathode_rest_v']:+.1f}",
          ug=f"{follower['grid_ground_rest_v']:+.1f}",
          ugk=f"{follower['ugk_rest_v']:+.1f}"),
    ]
    if "screen_v" in follower:
        lines.append(t("amp.follower_screen_line", ug2=f"{follower['screen_v']:.0f}",
                       ground=f"{follower['screen_ground_rest_v']:.0f}"))
    if "out_pos_v" not in follower:
        return lines
    lines.append(t(
        "amp.follower_swing_line",
        drive=f"{follower['half_swing']:.1f}",
        lo=f"{follower['out_neg_v']:+.1f}",
        hi=f"{follower['out_pos_v']:+.1f}",
        gklo=f"{follower['ugk_neg_v']:+.1f}",
        gkhi=f"{follower['ugk_pos_v']:+.1f}",
    ))
    return lines


def swing_lines(dist: dict, pair: bool = False) -> List[str]:
    """Operating-point swing block (``pair`` — the figures are those of
    a push-pull pair: ``i_min``/``i_max`` are then the current of the
    composite, the difference of the two tubes, and are named so):

    - Ua_pp with min–max — the actual anode voltage swing (for se_xfmr it
      exceeds Ub; the numbers existed in every method's dict, unshown);
    - Ia min–max — cutoff margin: i_min→0 is WHY a point is class AB;
    - grid drive in Vpp — the driver-stage requirement;
    - P1 fundamental power (DFT) — what an external meter would read
      (peak-based Pout overstates under compression);
    - PP: per-tube quiescent current (bias is set, Iq is the result).
    """
    lines = []
    ua_min, ua_max = dist.get("ua_min"), dist.get("ua_max")
    if ua_min is not None and ua_max is not None:
        lines.append(t("amp.swing_ua_line",
                       upp=f"{abs(ua_max - ua_min):.0f}",
                       lo=f"{min(ua_min, ua_max):.0f}",
                       hi=f"{max(ua_min, ua_max):.0f}"))
    i_min, i_max = dist.get("i_min"), dist.get("i_max")
    if i_min is not None and i_max is not None:
        low, high = sorted((i_min, i_max))
        if not pair:
            # a curve put through the readings goes a little below zero there
            low = max(low, 0.0)
        lines.append(t("amp.pp_composite_ia_line" if pair
                       else "amp.swing_ia_line",
                       lo=f"{low:.1f}", hi=f"{high:.1f}"))
    hs = dist.get("half_swing")
    if hs:
        lines.append(t("amp.drive_line", half=f"{hs:.1f}",
                       vpp=f"{2 * hs:.1f}"))
    p1 = dist.get("pout_fund_mw")
    if p1 is not None:
        lines.append(t("amp.p1_line", p1=watts_text(p1)))
    return lines + _rest_current_lines(dist)


def _rest_current_lines(dist: dict) -> List[str]:
    """What each tube of a pair draws at rest; nothing for a single one."""
    iq_pt = dist.get("iq_per_tube")
    if iq_pt is None:
        return []
    lowest = dist.get("i_min_per_tube")
    iq_b = dist.get(KEY_IQ_TUBE_B)
    if lowest is None:
        lines = [t("amp.iq_per_tube_line", iq=f"{iq_pt:.1f}")]
    else:
        # how far from cut-off a tube stays: what the class is read by
        lines = [t("amp.pp_tube_a_ia_line" if iq_b is not None
                   else "amp.pp_tube_ia_line", iq=f"{iq_pt:.1f}",
                   imin=f"{max(lowest, 0.0):.1f}")]
    if iq_b is not None:
        # two different tubes rest at points of their own: B's current,
        # and the difference that flows through the transformer at rest
        lines.append(t("amp.pp_tube_b_ia_line", iq=f"{iq_b:.1f}",
                       diff=f"{iq_pt - iq_b:+.1f}"))
    return lines


def point_offered(result: "Optional[OptimizerResult]") -> "Optional[OptPoint]":
    """The one point a run of the optimizer offers; None — it has none, or
    there was no run."""
    return None if result is None else result.offered


def optimizer_warning_texts(result: "OptimizerResult", feedback_on: bool) -> List[str]:
    """The warnings of an optimizer run in words — one list for the
    status of the run and for the report that prints its points: the
    codes the run raised, and, with feedback set on the panel, that the
    run knows nothing of it (its THD limit held the stage without it)."""
    codes: List[str] = []
    if getattr(result, "warning", None):
        codes.append(result.warning)
    codes.extend(getattr(result, "warnings", []))
    texts = [t(f"amp.opt_warn_{code}") for code in codes]
    # (what the panel says of the same stage; the run knew it no better)
    offered = point_offered(result)
    if offered is not None and offered.few_levels is not None:
        texts.append(t("amp.opt_point_few_levels", n=offered.few_levels))
    if offered is not None and result.thd_may_be is not None:
        texts.append(t("amp.opt_point_thd_not_told", thd=f"{offered.thd:.2f}", most=f"{result.thd_may_be:.2g}"))
    if feedback_on:
        texts.append(t("amp.opt_nfb_not_counted"))
    return texts


def imd_line(imd: Optional[Dict], reason: Optional[str],
             without_loop: bool = False) -> List[str]:
    """The intermodulation line of a stage: its figures with what they
    are — the two tones, the peak drive they were computed at, what the
    tones were passed through — or, without figures, the reason. A bare
    pair of percentages names neither a standard nor a swing, and a
    line that is simply absent reads as "no intermodulation".
    ``without_loop`` — feedback is set on the stage: the two tones pass
    the stage without the loop, and the line says so."""
    if imd:
        how = (t("amp.imd_by_model")
               if imd.get("method") == IMD_METHOD_MODEL
               else t("amp.imd_by_curves", n=imd.get("levels", 0)))
        if without_loop:
            how = t("amp.imd_without_loop", how=how)
        return [t(
            "amp.imd_line",
            f1=f"{IMD_F1_HZ:.0f}", f2=f"{IMD_F2_HZ:.0f}",
            ratio=f"{IMD_A1_FRACTION / IMD_A2_FRACTION:.0f}:1",
            swing=f"{imd.get('half_swing', 0.0):.1f}", how=how,
            imd2=f"{imd['imd2']:.2f}", imd3=f"{imd['imd3']:.2f}")]
    if reason:
        why = t(f"amp.imd_na_{reason}", n=IMD_MIN_CROSSINGS)
        return [muted(t("amp.imd_na_line", reason=why))]
    return []


def _how_the_loop_was_solved(loop: Dict) -> str:
    """On the model, on the curves — or on the curves by 5-point, when
    the method of the stage found no drive with the same output: the
    figures with and without feedback are then both 5-point's."""
    if loop.get("method") == NFB_METHOD_MODEL:
        return t("amp.nfb_by_model")
    fallback_from = loop.get("fallback_from")
    if fallback_from:
        return t("amp.nfb_by_curves_5point",
                 method=method_label(fallback_from))
    return t("amp.nfb_by_curves")


def _damping_text(factor: Optional[float]) -> str:
    """A damping factor as the panel writes it. Below one — a pentode
    behind a transformer — one decimal would leave a single digit of it,
    or none."""
    if factor is None:
        return NO_VALUE
    return f"{factor:.2f}" if factor < 1.0 else f"{factor:.1f}"


def feedback_lines(sr: SourceResult) -> List[str]:
    """Global feedback around the stage: its small-signal figures, and
    its distortion with the loop solved — at what output, at what drive,
    how deep the loop is there — or why it has no such figure. The
    distortion divided by the feedback factor is not shown anywhere: it
    holds for a small signal only and read as a result."""
    nfb = sr.nfb
    if not nfb:
        return []
    lines = [t(
        "amp.nfb_line",
        nfb_db=f"{nfb['nfb_db']:.1f}",
        gain=f"{nfb['gain_closed']:.1f}",
        gain_db=f"{nfb['gain_closed_db']:.1f}",
        zout=f"{nfb['zout_closed']:.2f}",
        df=_damping_text(nfb["df_closed"]),
    )]
    loop = sr.nfb_loop
    if loop:
        lines.append(t(
            "amp.nfb_thd_line", how=_how_the_loop_was_solved(loop),
            thd=f"{loop['thd']:.2f}", hd2_only=hd2_alone_mark(loop, t),
            thd_open=f"{loop['thd_open']:.2f}",
            hd2_only_open=hd2_alone_mark(loop, t, key=KEY_HD3_NOT_READ_OPEN),
            drive=f"{loop['drive']:.1f}", depth=f"{loop['depth_db']:.1f}"))
    elif sr.nfb_loop_error:
        why = t(f"amp.nfb_na_{sr.nfb_loop_error}")
        lines.append(muted(t("amp.nfb_thd_na", reason=why)))
    return lines


def analysis_error_html(error: str,
                        figures: Optional[Dict[str, str]] = None) -> str:
    """Why a stage was not analysed, for the panel and for the tools that
    refuse with it: ``error`` of the analysis with the ``figures`` its text
    names."""
    key = ANALYSIS_ERROR_KEYS.get(error)
    return t(key, **(figures or {})) if key else t("amp.analysis_failed")


def why_no_stage(result: Optional["AnalysisResult"]) -> str:
    """Why there is no stage to report or to verify, in the words of
    the panel: what its analysis was refused for, else no data."""
    if result is None or not result.error:
        return t("amp.no_data")
    return analysis_error_html(result.error, result.error_params)


def dist_error_html(code: Optional[str],
                    params: Optional[dict] = None) -> str:
    """Translate a diagnose_distortion code to a localized HTML message.

    Returns the generic analysis_failed message if code is missing or
    unknown. Codes match DIST_ERR_* constants from lm19.amplifier.
    ``params`` (``SourceResult.dist_error_params``) selects the richer
    ``…_range`` key variant — e.g. the bias diagnostics then NAME the
    measured Ug1 span instead of just saying "adjust Ug1".
    """
    if not code:
        return t("amp.analysis_failed")
    if params:
        key_range = f"amp.dist_err_{code}_range"
        translated = t(key_range, **{k: (v if isinstance(v, str) else as_set(v))
                                     for k, v in params.items()})
        if translated != key_range:
            return translated
    key = f"amp.dist_err_{code}"
    translated = t(key)
    # t() returns the key itself when missing — fall back to generic msg.
    if translated == key:
        return t("amp.analysis_failed")
    return translated


def why_no_load_sweep(sweep: LoadSweep) -> str:
    """Why no load of a sweep of the stage has figures, in words, for the plot
    of the loads and for "Optimize Ra": that the source asks for a screen
    voltage; else the reason the panel gives at its own load, with the figures
    it names; else - the panel has figures - the reasons the sweep left its
    points out for, all of them; else that the method of the panel reads none
    of the loads."""
    return _why_no_sweep(sweep, "msg.Ra_sweep_left_out", t(
        "msg.Ra_sweep_method_reads_none", method=method_label(sweep.method or "")))


def why_no_swing_sweep(sweep: LoadSweep) -> str:
    """The same of the swings of the stage."""
    return _why_no_sweep(sweep, "amp.no_swing_sweep_left_out", t(
        "amp.no_swing_sweep_few_levels", method=method_label(sweep.method or ""),
        volts=f"{MIN_SWEEP_SWING_V:g}"))


def _why_no_sweep(sweep: LoadSweep, left_out: str, unread: str) -> str:
    if sweep.needs_ug2:
        return t("amp.Needs_Ug2_cancelled")
    if sweep.dist_error:
        return dist_error_html(sweep.dist_error, sweep.dist_error_params)
    if sweep.left_out and not sweep.unread:
        return t(left_out, reasons=left_out_words(sweep.left_out, t))
    return dist_error_html(None) if sweep.method is None else unread


def harmonics_line(dist: Dict, hd2_decimals: int) -> str:
    """HD2, HD3, THD and the power they are at. A third harmonic the
    method did not read is no zero: a dash, without the unit of a figure,
    and the THD says it is the second alone."""
    hd3 = dist.get("hd3")
    thd = dist.get("thd", 0.0)
    return t(
        "amp.thd_line",
        hd2=f"{dist.get('hd2', 0.0):.{hd2_decimals}f}",
        hd3=NO_VALUE if hd3 is None else f"{hd3:.2f}%",
        thd=f"{thd:.2f}",
        hd2_only=hd2_alone_mark(dist, t),
        pout=watts_text(dist.get("pout_mw", 0.0)),
        thd_color=level_color_low_good(thd, THD_GOOD_MAX, THD_WARN_MAX),
    )


def high_harmonics_lines(dist: Dict) -> List[str]:
    """HD4 and HD5, each once it is worth a word."""
    told = [f"{name}={dist[key]:.2f}%" for name, key in (("HD4", "hd4"), ("HD5", "hd5"))
            if dist.get(key, 0.0) >= HD45_DISPLAY_THRESHOLD_PCT]
    return [muted("  ".join(told))] if told else []


def swing_clamped_lines(dist: Dict) -> List[str]:
    """The swing set on the panel is not the one the figures are at."""
    if not dist.get("manual_swing_clamped"):
        return []
    return [t("amp.swing_clamped",
              requested=f"{dist.get('requested_half_swing', 0.0):.1f}",
              used=f"{dist.get('half_swing', 0.0):.1f}")]


def format_source_results(
    sr: SourceResult,
    pa_max: float,
    ug2_filter: Optional[float] = None,
    pg2_max: float = 0.0,
) -> str:
    """Format a single SourceResult as HTML.

    Pure function: takes the SourceResult dataclass + amplifier params
    and returns the HTML fragment rendered in the Amplifier results
    panel. Falls back to ``dist_error_html(sr.dist_error)`` when no
    distortion data is available.
    """
    dist = sr.dist
    if not dist:
        return "<br>".join([*format_warnings_html(sr.warnings),
                            dist_error_html(sr.dist_error, sr.dist_error_params)])
    # (at a swing too small to read harmonics from there is a rest point alone)
    read = not dist.get("insufficient_signal")
    return "<br>".join([
        *format_warnings_html(sr.warnings),
        *swing_clamped_lines(dist),
        *([] if read else [t("amp.insufficient_signal")]),
        *_rest_point_lines(sr, ug2_filter),
        *(_distortion_lines(sr) + swing_lines(dist) if read else []),
        *windings_lines(sr.windings, sr.stage),
        *screen_feed_lines(sr.screen_feed),
        *follower_lines(sr.follower, dist),
        *imd_line(sr.imd, sr.imd_error, without_loop=bool(sr.nfb)),
        *_headroom_lines(sr.headroom),
        *_small_signal_lines(sr),
        *(feedback_lines(sr) if read else []),
        _dissipation_line(sr, pa_max, pg2_max),
        *_efficiency_lines(sr)])


def _rest_point_lines(sr: SourceResult, ug2_filter: Optional[float]) -> List[str]:
    """Where the stage rests, and where its current goes on the average under
    the signal once that is another."""
    dist = sr.dist
    rest = t(
        "amp.q_point_line",
        ua=f"{dist['ua_0']:.0f}",
        ia=f"{dist['ia_0']:.1f}",
        ug1=as_set(dist["ug1_0"]),
        cls=dist.get("amp_class", "?"),
    )
    # behind a series resistor the screen is not at the measured level
    screen_v = (sr.screen_feed or {}).get("screen_rest_v", ug2_filter)
    if screen_v is not None and screen_v > 0:
        rest += f"  Ug2={screen_v:.0f}V"
    ia_mean = dist.get("ia_mean")
    if ia_mean is None or dist["ia_0"] <= 0 or abs(
            ia_mean - dist["ia_0"]) < MEAN_SHIFT_SHOWN_SHARE * dist["ia_0"]:
        return [rest]
    return [rest, t(
        "amp.mean_point_line",
        ia=f"{ia_mean:.1f}",
        shift=f"{(ia_mean / dist['ia_0'] - 1.0) * PERCENT:+.1f}",
        ua=f"{dist['ua_mean']:.0f}")]


def _distortion_lines(sr: SourceResult) -> List[str]:
    """The harmonics, and how they were read."""
    dist = sr.dist
    lines = [harmonics_line(dist, _HD2_DECIMALS_SINGLE), *high_harmonics_lines(dist)]
    harmonics = dist.get("max_harmonic")
    if dist.get("method") == HD_METHOD_CHEBYSHEV and harmonics is not None and harmonics < _CHEBYSHEV_HARMONICS:
        lines.append(muted(t("amp.chebyshev_limited", n=harmonics)))
    # HD method actually used (engine resolves auto/dft/etc).
    # Surfaces fallbacks (e.g., DFT requested but no model →
    # 5-point) so the user knows what generated this THD.
    method_used = dist.get("method") or sr.method_used
    if method_used:
        lines.append(muted(t("amp.opt_method_used", method=method_label(method_used))))
    return lines


def _headroom_lines(headroom: Optional[Dict]) -> List[str]:
    """How far the stage can be driven, and what limits it on either side."""
    if not headroom:
        return []
    color = level_color_high_good(headroom["max_swing"], HEADROOM_GOOD_MIN, HEADROOM_WARN_MIN)
    swing = f"{headroom['max_swing']:.1f}"
    neg, pos = (drive_limit_text(headroom[end]) for end in ("clip_neg", "clip_pos"))
    return [f"<span style='color:{color}'>{t('amp.headroom_short', swing=swing)}</span> "
            f"{t('amp.clip_note', neg=neg, pos=pos)}"]


def _small_signal_lines(sr: SourceResult) -> List[str]:
    """Gain, output resistance and damping, with S/R/K measured beside them."""
    if not sr.stage:
        return [muted(t("amp.gain_na"))]
    return [t(
        "amp.gain_line",
        gain=f"{sr.stage['gain']:.1f}",
        gain_db=f"{sr.stage['gain_db']:.1f}",
        zout=f"{sr.stage['zout']:.1f}",
        df=_damping_text(sr.stage["df"]),
        method=_format_method_tag(sr.stage),
        muted_color=COLOR_MUTED_TEXT,
    ), *srk_beside_lines(sr)]


def _dissipation_line(sr: SourceResult, pa_max: float, pg2_max: float) -> str:
    """What the anode and the screen take against the card, with the resistor
    that would set the bias."""
    dist = sr.dist
    rest_w = dist["ua_0"] * dist["ia_0"] / MW_PER_W
    taken = dissipation_text(rest_w)
    # Show model-accurate Pa_avg when available
    if sr.pa_avg and sr.pa_avg.get("pa_avg_mw", 0) > 0:
        taken += " " + t("amp.pa_avg_note", pa=dissipation_text(sr.pa_avg["pa_avg_mw"] / MW_PER_W))
    # The resistor that would set this bias by itself; where nobody can tell the
    # current of the screen the figure is a bound. A follower has its cathode
    # resistor given: the figure would read as that one. A tube cut off sets
    # no bias by any.
    rk = None if sr.follower else bias_resistor_ohm(dist["ug1_0"], dist["ia_0"], sr.ig2_rest_ma)
    bias_resistor = ("" if rk is None else t(
        "amp.rk_auto_bias", rk=f"{AT_MOST_MARK if sr.ig2_rest_ma is None else ''}{rk:.0f}") + "  ")
    line = (bias_resistor + _pa_coloured(t("amp.pa_value", pa=taken), rest_w, pa_max)
            + f" / {t('amp.pa_max_line', max_pa=dissipation_limit_text(pa_max))}")
    if sr.pg2_mw is not None or sr.pg2_signal_mw is not None:
        line += "  " + screen_dissipation_text(sr.pg2_mw or 0.0, pg2_max, sr.pg2_signal_mw)
    return line


def _efficiency_lines(sr: SourceResult) -> List[str]:
    """The DC input and the efficiency: averaged over the signal by the model
    where there is one, else as the method of the stage gives them."""
    dist = sr.dist
    if sr.pa_avg and sr.pa_avg.get("pdc_avg_mw", 0) > 0:
        pdc_mw = _with_the_screen(sr.pa_avg["pdc_avg_mw"], sr)
    elif dist.get("pdc_mw") is not None and dist.get("eta_pct") is not None:
        pdc_mw = _with_the_screen(dist["pdc_mw"], sr)
    else:
        return []
    return [efficiency_line(pdc_mw, dist["pout_mw"] / pdc_mw * PERCENT)]


def _with_the_screen(anode_mw: float, sr: SourceResult) -> float:
    """What the supplies give the stage, of what that of the anode gives the
    anode: a screen on the anode is fed by the same one, through the load; a
    screen of its own takes what it dissipates, under the signal."""
    if sr.load_per_anode != 1.0:
        return anode_mw * sr.load_per_anode
    return anode_mw + (sr.pg2_signal_mw or sr.pg2_mw or 0.0)


def efficiency_line(pdc_mw: float, eta_pct: float) -> str:
    """The DC input of the stage and its efficiency — or, where the
    output power comes out above the DC input, the input alone with the
    reason the efficiency is not shown."""
    if eta_pct > ETA_PHYSICAL_LIMIT_PCT:
        return t("amp.eta_not_physical_line", pdc=f"{pdc_mw:.0f}")
    return t("amp.eta_pdc_line", pdc=f"{pdc_mw:.0f}", eta=f"{eta_pct:.1f}")
