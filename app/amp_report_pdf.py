"""Amplifier analysis PDF report.

Reuses the Amplifier tab's HTML results (``app.amplifier_report``) as the
text body and lays it out through the shared HTML printer
(``app.pdf_doc``), with the tab plots embedded as print-resolution
images. The text follows the report language of the configuration: the
caller builds it inside ``i18n_setup.locale_override``, so the global
``t()`` used here speaks the language of the document.

The section list :data:`AMP_REPORT_SECTIONS` plugs into the shared
``ReportOptionsDialog`` (``session_key="amp"``).
"""

import logging
import math
import re
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Mapping, Optional, Sequence, Tuple

from PySide6.QtGui import QPixmap

from app.amplifier_report import method_label, optimizer_warning_texts, point_offered, source_label
from app.pdf_doc import TABLE_OPEN as _TABLE_OPEN
from app.stage_text import (
    dissipation_sign, hd2_alone_mark, load_name, stage_lines, thd_of_a_point,
)
from app.ui_theme import COLOR_MUTED_TEXT
from app.verify_words import verify_warning_text
from i18n_setup import t
from lm19.amplifier import read_sweep_at
from lm19.amplifier.constants import (
    CIRCUIT_CF, CIRCUIT_PP, CLASS_A_POWER_OFF, CLASS_A_POWER_PERCENT, KEY_HD3_NOT_READ)
from lm19.constants import MW_PER_W, PERCENT, SOURCE_MEASUREMENTS
from lm19.label_formats import (
    MINUS_SIGN,
    NO_VALUE,
    as_set,
    limits_as_set,
    power_text,
    significant,
    warned,
    figure_text,
)
from lm19.ltspice_verify import (
    PAIR_TUBES,
    VERIFY_F0_HZ,
    VERIFY_WARN_CANCELLED,
    VERIFY_WARN_RUN_FAILED,
    SimulatedTube,
)

if TYPE_CHECKING:
    from lm19.amp_engine import AmpParams, AnalysisResult, SourceResult
    from lm19.ltspice_verify import VerifyResult, VerifyRun
    from lm19.optimizer import OptimizerConstraints, OptimizerResult

log = logging.getLogger(__name__)

# ── module local constants ──
_SPECTRUM_MIN_HARMONICS = 2       # need at least HD2+HD3 for a spectrum
_MAX_SPECTRUM_HARMONIC = 9        # HD2..HD9 — what the engine can produce
_DB_PER_DECADE = 20.0             # decibels of a tenfold amplitude ratio
# A harmonic below this share of the fundamental, per cent, is the rounding of
# the solve and no figure of the stage: the even ones a pair cancels.
_LEAST_HARMONIC_PCT = 0.001
# The units of a document, which are the same in every language, by what the
# language of the text calls them (the keys of ``common.*``).
_UNITS = {"mA_V": "mA/V", "kOhm": "kΩ", "Ohm": "Ω", "mW": "mW", "W": "W",
          "mA": "mA", "A": "A", "V": "V", "dB": "dB", "Hz": "Hz"}
# The points of the optimizer a report lists: the best one and the
# nearest of the front — a page of them tells no more than these.
_OPTIMIZER_ROWS = 8


# Printed precision of the comparison table, and of the mean currents in it.
_VERIFY_DECIMALS = 2
_MEAN_DECIMALS = 1


def in_the_units_of_a_document(html: str) -> str:
    """A text of the panel with the units after its figures, and of the names
    of its rows, written as the rest of the document writes them: a figure of
    the panel in the volts of the window stood under "Ub 250 V"."""
    names = {t(f"common.{key}"): unit for key, unit in _UNITS.items()}
    known = "|".join(re.escape(name) for name in
                     sorted(names, key=len, reverse=True))
    # (a figure of its own in brackets may stand before the unit)
    return re.sub(rf"((?<![\w.,])\d[\d.,]*(?:</\w+>|\))*\s*|, (?=(?:{known})<))"
                  rf"({known})(?!\w)",
                  lambda found: found[1] + names[found[2]], html)


def _muted(text: str) -> str:
    return f'<span style="color:{COLOR_MUTED_TEXT}">{escape(text)}</span>'


def _fmt_num(value: Optional[float], decimals: int = _VERIFY_DECIMALS) -> str:
    return figure_text(value, decimals)


def _fmt_delta(sim: Optional[float], ref: Optional[float], decimals: int = _VERIFY_DECIMALS) -> str:
    """How far the simulation is from the engine, in per cent of the
    engine's figure. A figure that PRINTS as zero is no reference: a
    harmonic of 0.00 % against 0.00 % is not "+263052 %"."""
    if sim is None or ref is None or abs(ref) < 0.5 * 10.0 ** -decimals:
        return NO_VALUE
    # adding zero turns the "minus zero" a rounding leaves into zero
    return f"{round((sim - ref) / ref * PERCENT) + 0:+.0f} %"


def _model_in_words(tube: SimulatedTube) -> str:
    """The model a tube was simulated by: its type, whether it is the model
    of the analysis or a fresh fit, the data."""
    key = ("report.Verify_model_loaded" if tube.model_loaded
           else "report.Verify_model_fresh")
    text = t(key, type=source_label(
        tube.model_type, {tube.model_type: tube.reference_tube}))
    return f"{text} [{tube.data_label}]" if tube.data_label else text


def _simulated_basis(verify_result: "VerifyResult") -> str:
    """What LTspice simulated, in words: the kind of run and the model — of
    both tubes where the pair is made of two."""
    if not verify_result.model_type:
        return str(verify_result.basis)
    models = [_model_in_words(tube) for tube in verify_result.tubes]
    return t("report.Verify_col_ltspice", hz=f"{VERIFY_F0_HZ:g}",
             model=(models[0] if len(models) == 1 else t(
                 "report.Verify_two_models", a=models[0], b=models[1])))


def _warning_line(warning: Dict, stage_simulated: bool) -> str:
    """A warning of the check, a marked line. One stopped before the run of
    the stage itself says that; one of the fit of a tube of a pair names it."""
    if warning["code"] == VERIFY_WARN_CANCELLED and not stage_simulated:
        return warned(t("report.Verify_unfinished"))
    text = verify_warning_text(warning)
    return warned(f"{warning['tube']}: {text}" if "tube" in warning else text)


def _said_of_the_run(verify_result: "VerifyResult") -> List[str]:
    """What the check has to say of itself before its figures: that it was
    stopped, what the runs warned of, how close the fits came."""
    # (a run of the stage that was made and failed has its own warning)
    simulated = verify_result.stage_run is not None or any(
        warning["code"] == VERIFY_WARN_RUN_FAILED and warning["share"] >= PERCENT
        for warning in verify_result.warnings)
    lines = [_warning_line(warning, simulated) for warning in verify_result.warnings]
    tubes = verify_result.tubes
    for name, tube in zip(PAIR_TUBES, tubes):
        if tube.fit_rms_ma is not None:
            rms = f"{tube.fit_rms_ma:.2f}"
            lines.append(t("report.Verify_fit_line", rms=rms)
                         if len(tubes) == 1 else
                         t("report.Verify_fit_line_tube", tube=name, rms=rms))
    return lines


@dataclass(frozen=True)
class EngineFigures:
    """The figures of the program a check in LTspice stands beside."""

    basis: str                          # the source and the method, in the words of the interface
    thd: Optional[float] = None         # %
    hd2: Optional[float] = None
    hd3: Optional[float] = None
    # the method did not read the third harmonic: the THD is the second alone
    hd3_not_read: bool = False
    pout_fund_mw: Optional[float] = None
    # else the power is that of the peaks of the output
    pout_is_fund: bool = True
    ia_mean: Optional[float] = None     # mA, under the signal
    ia_mean_tube_b: Optional[float] = None
    imd: Optional[Dict] = None
    sweep_amp: Optional[List[Dict]] = None


def build_verify_table_html(verify_result: "VerifyResult", engine: Optional[EngineFigures], *,
                            show_path: bool = True) -> str:
    """Engine-vs-LTspice comparison table (HTML for panel and report).

    Every column is labelled with its basis (method-visibility rule);
    the engine side may be absent (``None``) — the simulation
    numbers are then shown alone. ``show_path=False`` — a document that
    may leave the computer names the folder of the simulation files,
    not the path to it.
    """
    runs = verify_result.runs
    if not runs and not verify_result.warnings:
        return ""
    parts: List[str] = [f"<b>{escape(t('report.Verify_table_title'))}</b>"]
    parts.extend(_muted(line) for line in _said_of_the_run(verify_result))
    if verify_result.workdir:
        # where the .sub/.cir/.log live — the user can re-run them
        # manually in the LTspice GUI
        where = (verify_result.workdir if show_path
                 else Path(verify_result.workdir).name)
        parts.append(_muted(t("report.Verify_workdir_line", path=where)))
    # the figures of the stage are those of the run at its drive: one at
    # another drive is no result of it
    of_the_stage = verify_result.stage_run
    if of_the_stage is not None:
        parts.append(_table_of_the_stage(of_the_stage, verify_result, engine))
        if engine is not None and not engine.pout_is_fund:
            parts.append(_muted(t("report.Verify_pout_peak_note")))
    if any(run is not of_the_stage for run in runs):
        if of_the_stage is None:
            # no table above says what was simulated
            parts.append(_muted(_simulated_basis(verify_result)))
        parts.append(_table_of_the_drives(runs, engine))
    if verify_result.imd is not None:
        imd = (engine.imd if engine is not None else None) or {}
        parts.append(escape(t(
            "report.Verify_imd_line",
            imd2_engine=_fmt_num(imd.get("imd2")),
            imd2_ltspice=_fmt_num(verify_result.imd.get("imd2")),
            imd3_engine=_fmt_num(imd.get("imd3")),
            imd3_ltspice=_fmt_num(verify_result.imd.get("imd3")))))
        parts.append(_muted(t("report.Verify_imd_caveat")))
    return "<br>".join(parts)


def _table_of_the_stage(run: "VerifyRun", verify_result: "VerifyResult",
                        engine: Optional[EngineFigures]) -> str:
    """The stage at its drive: a figure a row, of the engine, of LTspice, and
    how far the two are apart."""
    ref = engine or EngineFigures(NO_VALUE)
    # a THD the engine read without the third harmonic says so: a
    # difference from the simulation is then no error of the engine
    mark = hd2_alone_mark({KEY_HD3_NOT_READ: ref.hd3_not_read}, t)
    rows = [("THD, %", ref.thd, run.thd_pct, _VERIFY_DECIMALS, mark),
            ("HD2, %", ref.hd2, run.hd_pct.get(2), _VERIFY_DECIMALS, ""),
            ("HD3, %", ref.hd3, run.hd_pct.get(3), _VERIFY_DECIMALS, ""),
            ("Pout, mW", ref.pout_fund_mw, run.pout_fund_mw, _VERIFY_DECIMALS, "")]
    if verify_result.tube_b is None:
        means = [(t("report.Verify_row_ia_mean"), ref.ia_mean, run.ia_avg_ma)]
    else:
        means = [(t("report.Verify_row_ia_mean_tube", tube=tube), of_the_engine, mean)
                 for tube, of_the_engine, mean in zip(
                     PAIR_TUBES, (ref.ia_mean, ref.ia_mean_tube_b), (run.ia_avg_ma, run.ia_avg_b_ma))]
    rows.extend((label, of_the_engine, mean, _MEAN_DECIMALS, "")
                for label, of_the_engine, mean in means if mean is not None)
    head = (t("report.Verify_col_metric"), ref.basis, _simulated_basis(verify_result), t("report.Verify_col_delta"))
    return "".join((
        _TABLE_OPEN, "<tr>", *(f"<th>{escape(text)}</th>" for text in head), "</tr>",
        *(f"<tr><td>{escape(label)}</td><td>{_fmt_num(of_the_engine, decimals)}{escape(marked)}</td>"
          f"<td>{_fmt_num(simulated, decimals)}</td><td>{_fmt_delta(simulated, of_the_engine)}</td></tr>"
          for label, of_the_engine, simulated, decimals, marked in rows),
        "</table>"))


def _table_of_the_drives(runs: Sequence["VerifyRun"], engine: Optional[EngineFigures]) -> str:
    """THD at the drive of every run made, and the engine's sweep there, as its
    curve is drawn — a dash where the sweep has no rows around it: the
    nearest row is the figure of another drive."""
    sweep = (engine.sweep_amp if engine is not None else None) or []
    head = (t("report.Verify_th_swing"), t("report.Verify_th_engine"), t("report.Verify_th_ltspice"))
    table = [f"<br><b>{escape(t('report.Verify_sweep_title'))}</b>",
             _TABLE_OPEN, "<tr>", *(f"<th>{escape(text)}</th>" for text in head), "</tr>"]
    for run in runs:
        row = read_sweep_at(sweep, "half_swing", run.half_swing) or {}
        table.append(
            f"<tr><td>{run.half_swing:.2f}</td>"
            f"<td>{_fmt_num(row.get('thd'))}{escape(hd2_alone_mark(row, t))}</td>"
            f"<td>{_fmt_num(run.thd_pct)}</td></tr>")
    return "".join((*table, "</table>"))


def figures_of_the_stage(
    result: "AnalysisResult",
) -> Tuple[Optional[str], Optional[Dict], Optional["SourceResult"]]:
    """``(source name, distortion, source result)`` a report of a stage and
    its check in LTspice are about; ``(None, None, None)`` when the
    analysis produced no distortion.

    A push-pull analysis keeps the distortion of the pair on the
    result itself, the other circuits per source. Among several
    sources a model source wins over the measurements.
    """
    if result.circuit == CIRCUIT_PP:
        # a pair has one set of figures, kept under the first key;
        # what they were computed on is said by the result itself
        first = next(iter(result.per_source.values()), None)
        if first is None or result.pp_dist is None:
            return None, None, None
        return result.pp_source, result.pp_dist, first
    figured = {name: source for name, source in result.per_source.items()
               if source.dist is not None}
    if not figured:
        return None, None, None
    name = next((name for name in figured if name != SOURCE_MEASUREMENTS),
                SOURCE_MEASUREMENTS)
    return name, figured[name].dist, figured[name]


def figures_computed_on(result: "AnalysisResult") -> List[str]:
    """What the figures of ``result`` were computed on, for the header of
    the report: the sources of a single-ended stage; a pair keeps its
    figures under the key of the measured curves whatever computed them —
    what did is ``pp_source`` (the ticked model, or the curves)."""
    if result.circuit == CIRCUIT_PP:
        return [result.pp_source]
    return list(result.per_source)


def build_amp_header_lines(
    params: Optional["AmpParams"],
    *,
    data_label: str = "",
    sources: Sequence[str] = (),
    reference_tubes: Optional[Mapping[str, str]] = None,
    used_method: str = "",
    methods_by_source: Optional[Mapping[str, str]] = None,
    analysed_swing: Optional[float] = None,
    tube_b: str = "",
) -> List[str]:
    """Header lines of the amplifier report (pure, testable): the data
    the analysis ran on, the stage in full, the HD method.

    ``params`` is the ``AmpParams`` the analysis actually ran with;
    ``data_label`` names the analysed series (the plot may hold several
    tubes — the reader must know whose numbers these are); ``sources`` —
    what the figures were computed on (the measured curves, a model),
    ``reference_tubes`` — of which tubes those of them are that were not
    fitted to the data (``AnalysisResult.reference_tubes``);
    ``used_method`` — the HD method the figures come from, which is not
    the one asked for when that one is "auto" or could not be used;
    ``methods_by_source`` — that of each source, where there are several:
    on auto the curves are read by one and a model by another.
    The date of the document is not here: it stands in the footer.
    """
    lines: List[str] = []
    if data_label:
        computed_on = ", ".join(source_label(name, reference_tubes)
                                for name in sources)
        lines.append(
            t("report.Amp_data_on", label=data_label, sources=computed_on)
            if computed_on else t("report.Amp_data", label=data_label))
    if params is None:
        return lines
    lines.extend(stage_lines(params, t, analysed_swing=analysed_swing,
                             tube_b=tube_b))
    asked = method_label(params.hd_method)
    used = method_label(used_method) if used_method else ""
    if len(set((methods_by_source or {}).values())) > 1:
        used = ", ".join(
            f"{method_label(method)} ({source_label(name, reference_tubes)})"
            for name, method in methods_by_source.items())
    if used and used != asked:
        lines.append(t("report.Amp_method_used", asked=asked, used=used))
    else:
        lines.append(t("amp.opt_method_used", method=used or asked))
    return lines


def build_spectrum_table_html(dist: Dict, computed_on: str = "") -> str:
    """The harmonics of the stage as a table: each in per cent of the
    fundamental and in decibels below it. A table reads the small
    harmonics a linear bar chart draws on its zero line, and takes two
    lines of the page where the chart took most of it. ``computed_on`` —
    whose they are and by which method: among several sources the report has
    the figures of each. ``""`` when fewer than two harmonics are known."""
    known = [(n, float(dist[f"hd{n}"]))
             for n in range(2, _MAX_SPECTRUM_HARMONIC + 1)
             if dist.get(f"hd{n}") is not None]
    if len(known) < _SPECTRUM_MIN_HARMONICS:
        return ""

    def decibels(percent: float) -> str:
        level = f"{_DB_PER_DECADE * math.log10(percent / PERCENT):.0f}"
        return level.replace("-", MINUS_SIGN)

    head = "".join(f"<th>HD{n}</th>" for n, _ in known)
    share = level = ""
    for _n, value in known:
        percent, below = significant(value), NO_VALUE
        if 0.0 < value < _LEAST_HARMONIC_PCT:
            percent = escape(f"< {as_set(_LEAST_HARMONIC_PCT)}")
            below = escape(f"< {decibels(_LEAST_HARMONIC_PCT)}")
        elif value > 0.0:
            below = decibels(value)
        share += f"<td>{percent}</td>"
        level += f"<td>{below}</td>"
    of = f" {_muted(computed_on)}" if computed_on else ""
    return (f"<b>{escape(t('report.Amp_spectrum_title'))}</b>{of}<br>"
            f"{_TABLE_OPEN}<tr><th></th>{head}</tr>"
            f"<tr><td>%</td>{share}</tr><tr><td>dB</td>{level}</tr>"
            "</table>")


def build_optimizer_html(result: "OptimizerResult", constraints: "OptimizerConstraints", *,
                         at_the_best: bool, feedback: bool = False) -> str:
    """What the optimizer was asked for, the points it offers and
    whether the stage analysed in the report is its best one — a Pareto
    plot alone says none of the three. ``""`` without a result.

    ``constraints`` — what the run was asked, its circuit among them;
    ``at_the_best`` — the stage of the report stands at the best point
    (``AmpControlPanel.holds_point``); ``feedback`` — it has a feedback
    loop, which the optimizer does not count."""
    best = point_offered(result)
    if best is None:
        return ""
    asked = [t("amp.opt_target") + ": "
             + t(f"amp.opt_{constraints.target}")]
    asked.append(f"Pa max {limits_as_set(constraints.pa_max_w, constraints.pa_max_b_w)} W")
    if constraints.pg2_max_w:
        asked.append(f"Pg2 max {limits_as_set(constraints.pg2_max_w, constraints.pg2_max_b_w)} W")
    if constraints.ua_max_v:
        asked.append(f"Ua max {as_set(constraints.ua_max_v)} V")
    if constraints.pout_min_w:
        asked.append(f"{t('amp.opt_pout_min')} "
                     f"{as_set(constraints.pout_min_w)} W")
    if constraints.thd_max_pct:
        asked.append(f"{t('amp.opt_thd_max')} "
                     f"{as_set(constraints.thd_max_pct)} %")
    if constraints.circuit == CIRCUIT_PP and constraints.class_a_power_mode != CLASS_A_POWER_OFF:
        of = t("amp.class_a_percent") if constraints.class_a_power_mode == CLASS_A_POWER_PERCENT else "W"
        asked.append(f"{t('amp.class_a_label')} {as_set(constraints.class_a_power_value)} {of}")
    front = list(result.refined_pareto or result.pareto_front)
    listed = [best] + [point for point in front if point is not best]
    head = ["", "Ub, V", f"{load_name(constraints.circuit, t)}, kΩ", "Ug1, V",
            f"{t('amp.opt_col_swing')} ±, V", "Ug2, V", "THD, %",
            # (what Rl gets, beside a stage whose figures count Rk too)
            f"Pout ({load_name(CIRCUIT_CF, t)})" if constraints.circuit == CIRCUIT_CF else "Pout",
            "Pa, W", "Pg2, W", t("amp.opt_col_class")]
    rows = [_TABLE_OPEN, "<tr>" + "".join(
        f"<th>{escape(text)}</th>" for text in head) + "</tr>"]
    for point in listed[:_OPTIMIZER_ROWS]:
        cells = [
            t("report.Amp_opt_best") if point is best else "",
            as_set(point.ub), as_set(point.ra), as_set(point.ug1),
            significant(point.half_swing) if point.half_swing else NO_VALUE,
            as_set(point.ug2) if point.ug2 else NO_VALUE,
            significant(point.thd) + thd_of_a_point(point, t), power_text(point.pout_mw),
            f"{dissipation_sign(point)} "
            f"{significant(point.pa_mw / MW_PER_W)}".lstrip(),
            f"{dissipation_sign(point)} {significant(point.pg2_mw / MW_PER_W)}".lstrip()
            if point.pg2_mw else NO_VALUE,
            str(point.amp_class)]
        rows.append("<tr>" + "".join(
            f"<td>{escape(cell)}</td>" for cell in cells) + "</tr>")
    rows.append("</table>")
    applied = t("report.Amp_opt_applied" if at_the_best
                else "report.Amp_opt_not_applied")
    # what the panel said of the run is said of its points here too: a
    # "best" of two milliwatts reads as a result without it
    warnings = [warned(escape(text))
                for text in optimizer_warning_texts(result, feedback)]
    return "<br>".join([
        f"<b>{escape(t('report.Amp_opt_title'))}</b>",
        escape("; ".join(asked)),
        *warnings,
        "".join(rows),
        _muted(applied),
    ])


def generate_amp_pdf_report(
    path: str,
    *,
    tube_type: str,
    header_lines: List[str],
    results_html: str,
    images: List[Tuple[str, QPixmap]],
    verify_html: str = "",
    spectrum_html: str = "",
    optimizer_html: str = "",
) -> None:
    """Write the amplifier report PDF.

    Args:
        path: output PDF file path.
        tube_type: what the report is about, for the title: the tube,
            the lamp and the mode of the data analysed.
        header_lines: plain-text header lines (escaped here).
        results_html: HTML fragment of the results panel ("" = omitted).
        images: (caption, pixmap) pairs, drawn in order.
        verify_html: LTspice-verification block ("" = omitted).
        spectrum_html: table of the harmonics ("" = omitted).
        optimizer_html: what the optimizer was asked and offers
            ("" = omitted).

    Raises:
        OSError: when the output file cannot be written (locked by a
            viewer, missing directory) — QTextDocument.print_, like
            QPainter, swallows write errors silently.
    """
    from app.pdf_doc import print_html_pdf, report_footer

    parts: List[str] = [
        f"<h2>{escape(t('report.Amp_title', tube=tube_type))}</h2>",
    ]
    parts.extend(f"<p>{escape(line)}</p>" for line in header_lines)
    for block in (results_html, spectrum_html, verify_html, optimizer_html):
        if block:
            parts.append("<hr>")
            parts.append(in_the_units_of_a_document(block))
    print_html_pdf(path, parts, images, footer=report_footer(t))
