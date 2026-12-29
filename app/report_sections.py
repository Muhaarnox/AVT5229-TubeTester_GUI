"""What the printed documents may be made of: the parts their dialogs offer,
by the words the settings (``report_sections``) and the documents know them by.

The dialog, the settings and the documents take the parts from here: a new one
is added to its list, and the document asks for it by its name.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Set, Tuple

log = logging.getLogger(__name__)

# ── the report of a measurement ──
SECTION_NOMINAL = "nominal"
SECTION_SCAN_SETTINGS = "scan_settings"
SECTION_SRK = "srk"
SECTION_QUALITY = "quality"
SECTION_DISTORTION = "distortion"
SECTION_PLOT_CURVES = "plot_curves"
SECTION_PLOT_TRANSFER = "plot_transfer"
# ── of several of them ──
SECTION_CMP_TABLE = "cmp_table"
SECTION_CMP_PLOT = "cmp_plot"
# ── the certificate of a matched group ──
SECTION_CERT_CONDITIONS = "cert_conditions"
SECTION_CERT_METRICS = "cert_metrics"
SECTION_CERT_PLOT = "cert_plot"
# ── the report of an amplifier stage ──
SECTION_AMP_RESULTS = "amp_results"
SECTION_AMP_LTSPICE = "amp_ltspice"
SECTION_AMP_SPECTRUM = "amp_spectrum"
SECTION_AMP_THD_SWEEP = "amp_plot_thd_sweep"
SECTION_AMP_RA_SWEEP = "amp_plot_ra_sweep"
SECTION_AMP_PARETO = "amp_plot_pareto"


@dataclass(frozen=True)
class ReportSection:
    """One toggleable report section (dialog checkbox + config CSV token)."""

    sid: str        # stable id used in config CSV and the ``sections`` set
    label_key: str  # i18n key of the dialog checkbox label
    default_on: bool = True


REPORT_SECTIONS: Tuple[ReportSection, ...] = (
    ReportSection(SECTION_NOMINAL, "report.Sec_nominal"),
    ReportSection(SECTION_SCAN_SETTINGS, "report.Sec_scan_settings"),
    ReportSection(SECTION_SRK, "report.Sec_srk"),
    ReportSection(SECTION_QUALITY, "report.Sec_quality"),
    ReportSection(SECTION_DISTORTION, "report.Sec_distortion"),
    ReportSection(SECTION_PLOT_CURVES, "report.Sec_plot_curves"),
    ReportSection(SECTION_PLOT_TRANSFER, "report.Sec_plot_transfer"),
)
COMPARISON_SECTIONS: Tuple[ReportSection, ...] = (
    ReportSection(SECTION_CMP_TABLE, "report.Sec_cmp_table"),
    ReportSection(SECTION_CMP_PLOT, "report.Sec_cmp_plot"),
)
CERT_SECTIONS: Tuple[ReportSection, ...] = (
    ReportSection(SECTION_CERT_CONDITIONS, "report.Sec_cert_conditions"),
    ReportSection(SECTION_CERT_METRICS, "report.Sec_cert_metrics"),
    ReportSection(SECTION_CERT_PLOT, "report.Sec_cert_plot"),
)
AMP_REPORT_SECTIONS: Tuple[ReportSection, ...] = (
    ReportSection(SECTION_AMP_RESULTS, "report.Sec_amp_results"),
    ReportSection(SECTION_AMP_LTSPICE, "report.Sec_amp_ltspice"),
    ReportSection(SECTION_AMP_SPECTRUM, "report.Sec_amp_spectrum"),
    ReportSection(SECTION_AMP_THD_SWEEP, "report.Sec_amp_thd_sweep"),
    ReportSection(SECTION_AMP_RA_SWEEP, "report.Sec_amp_ra_sweep"),
    ReportSection(SECTION_AMP_PARETO, "report.Sec_amp_pareto"),
)
SECTION_IDS = frozenset(s.sid for s in REPORT_SECTIONS)
COMPARISON_SECTION_IDS = frozenset(s.sid for s in COMPARISON_SECTIONS)
CERT_SECTION_IDS = frozenset(s.sid for s in CERT_SECTIONS)
AMP_SECTION_IDS = frozenset(s.sid for s in AMP_REPORT_SECTIONS)
# One-page summary preset for the options dialog.
BRIEF_SECTION_IDS = frozenset({SECTION_NOMINAL, SECTION_SRK, SECTION_QUALITY, SECTION_PLOT_CURVES})


def sections_from_config(csv: str) -> Set[str]:
    """Enabled section ids from the ``report_sections`` config CSV.

    Empty/blank string means "section defaults". Unknown tokens are
    dropped loudly (config typos must not silently shrink the report).
    """
    if not csv.strip():
        return {s.sid for s in REPORT_SECTIONS if s.default_on}
    ids = {tok.strip() for tok in csv.split(",") if tok.strip()}
    unknown = ids - SECTION_IDS
    if unknown:
        log.warning("report_sections: unknown section ids ignored: %s",
                    sorted(unknown))
    return ids & SECTION_IDS
