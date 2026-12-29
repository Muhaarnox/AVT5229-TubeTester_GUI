"""PDF report options dialog: section checkboxes, language, presets.

Shared by every PDF export entry point (main window, Compare tab). The
section list comes from :data:`app.report_sections.REPORT_SECTIONS` (source of
truth); sections whose data is unavailable are greyed out with the
reason in the tooltip instead of being hidden (failure visibility).

Dialog choices are remembered for the session in a module-level store;
permanent defaults live in ``config/app.json`` (``report_language``,
``report_sections``, ``report_ask``) — config files are read-only for
the UI, same pattern as the matching-algorithm dropdowns.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Dict, Optional, Set, Tuple

from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.report_sections import (
    BRIEF_SECTION_IDS,
    REPORT_SECTIONS,
    ReportSection,
    sections_from_config,
)
from app.widget_factory import ok_and_cancel
from i18n_setup import available_locales, t

if TYPE_CHECKING:
    from lm19.app_config import AppConfig

log = logging.getLogger(__name__)


@dataclass
class _Chosen:
    """What was chosen in the dialog last; ``None`` — nothing yet: the
    configuration says."""

    sections: Optional[Set[str]] = None
    ask: Optional[bool] = None
    bw_print: Optional[bool] = None


# Session memory for dialog choices, per report kind ("scan", "amp", …) —
# config stays read-only.
_SESSION: Dict[str, _Chosen] = {}


def resolve_report_language(config: Optional[AppConfig]) -> str:
    """Report language from ``app.json: report_language`` ONLY (no UI
    selector by design). "" → English (documented default); a
    code without a ``locales/<code>.json`` file → English with a loud
    WARNING (a config typo must not silently switch the document language).
    """
    code = (getattr(config, "report_language", "") or "").strip()
    if not code:
        return "en"
    if code not in available_locales():
        log.warning(
            "report_language '%s' has no locales/%s.json — "
            "falling back to English", code, code)
        return "en"
    return code


def reset_session() -> None:
    """Forget session choices (tests / locale switch)."""
    _SESSION.clear()


@dataclass(frozen=True)
class ReportOptions:
    """User's choice for one PDF export. ``bw_print`` — the plots of
    the report are drawn for a black-and-white printer."""

    sections: Set[str]
    language: str
    bw_print: bool = False


class ReportOptionsDialog(QDialog):
    """Checkbox-per-section options dialog for PDF export."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        available: Dict[str, str],
        sections: Set[str],
        specs: Tuple[ReportSection, ...] = REPORT_SECTIONS,
        bw_print: Optional[bool] = None,
    ) -> None:
        """``available``: sid → "" when the section has data, else the
        i18n key of the reason it is unavailable (greyed out).
        ``specs`` selects the section list (scan report by default).
        ``bw_print``: the state the "for a black-and-white printer"
        checkbox opens with; ``None`` — the report has no plots that can
        be redrawn for one, and the checkbox is not there.
        The report language is NOT chosen here — it comes from
        ``app.json: report_language`` (see ``resolve_report_language``).
        """
        super().__init__(parent)
        self.setWindowTitle(t("report.Dlg_title"))
        self.setMinimumWidth(360)
        self._specs = specs

        layout = QVBoxLayout(self)

        group = QGroupBox(t("report.Dlg_sections"))
        group_lay = QVBoxLayout(group)
        self._boxes: Dict[str, QCheckBox] = {}
        for spec in specs:
            cb = QCheckBox(t(spec.label_key))
            reason = available.get(spec.sid, "")
            if reason:
                cb.setEnabled(False)
                cb.setChecked(False)
                cb.setToolTip(t(reason))
            else:
                cb.setChecked(spec.sid in sections)
                cb.setToolTip(t("report.Tip_section"))
            self._boxes[spec.sid] = cb
            group_lay.addWidget(cb)
        layout.addWidget(group)

        presets = QHBoxLayout()
        btn_full = QPushButton(t("report.Dlg_preset_full"))
        btn_full.setToolTip(t("report.Tip_preset_full"))
        btn_full.setAutoDefault(False)
        btn_full.clicked.connect(
            lambda: self._apply_preset({s.sid for s in self._specs}))
        presets.addWidget(btn_full)
        if specs is REPORT_SECTIONS:
            btn_brief = QPushButton(t("report.Dlg_preset_brief"))
            btn_brief.setToolTip(t("report.Tip_preset_brief"))
            btn_brief.setAutoDefault(False)
            btn_brief.clicked.connect(
                lambda: self._apply_preset(set(BRIEF_SECTION_IDS)))
            presets.addWidget(btn_brief)
        presets.addStretch(1)
        layout.addLayout(presets)

        self.bw_print_cb: Optional[QCheckBox] = None
        if bw_print is not None:
            self.bw_print_cb = QCheckBox(t("report.Dlg_bw_print"))
            self.bw_print_cb.setToolTip(t("report.Tip_bw_print"))
            self.bw_print_cb.setChecked(bw_print)
            layout.addWidget(self.bw_print_cb)

        self.dont_ask_cb = QCheckBox(t("report.Dlg_dont_ask"))
        self.dont_ask_cb.setToolTip(t("report.Tip_dont_ask"))
        layout.addWidget(self.dont_ask_cb)

        layout.addWidget(ok_and_cancel(self))

    def _apply_preset(self, ids: Set[str]) -> None:
        for sid, cb in self._boxes.items():
            if cb.isEnabled():
                cb.setChecked(sid in ids)

    def selected_sections(self) -> Set[str]:
        """Checked AND available sections only — a disabled checkbox can
        never smuggle its section into the PDF."""
        return {sid for sid, cb in self._boxes.items()
                if cb.isEnabled() and cb.isChecked()}

    def dont_ask(self) -> bool:
        return self.dont_ask_cb.isChecked()

    def bw_print(self) -> bool:
        """The plots are asked to be drawn for a black-and-white
        printer (never, where the dialog does not offer it)."""
        return bool(self.bw_print_cb is not None
                    and self.bw_print_cb.isChecked())


def ask_report_options(
    parent: Optional[QWidget],
    available: Dict[str, str],
    config: AppConfig,
    *,
    dialog_cls: Callable[..., ReportOptionsDialog] = ReportOptionsDialog,
    specs: Tuple[ReportSection, ...] = REPORT_SECTIONS,
    session_key: str = "scan",
    bw_print_offered: bool = False,
) -> Optional[ReportOptions]:
    """Resolve report options for one export; ``None`` = user cancelled.

    Honors the per-``session_key`` "don't ask again" flag and
    ``config.report_ask``; in the silent path the remembered/config
    sections are still clipped to what is actually available. The
    language always comes from the config (``resolve_report_language``).
    ``bw_print_offered`` — the caller can redraw the plots of the report
    for a black-and-white printer: the choice starts from
    ``config.report_bw_print``, is remembered for the session, and is
    never made for a caller that does not offer it.
    """
    chosen = _SESSION.setdefault(session_key, _Chosen())
    if chosen.sections is not None:
        remembered = chosen.sections
    elif specs is REPORT_SECTIONS:
        remembered = sections_from_config(config.report_sections)
    else:
        remembered = {s.sid for s in specs if s.default_on}
    language = resolve_report_language(config)
    ask = bool(config.report_ask if chosen.ask is None else chosen.ask)
    bw_print = bool(bw_print_offered and (
        config.report_bw_print if chosen.bw_print is None else chosen.bw_print))

    if not ask:
        usable = {sid for sid in remembered if not available.get(sid, "")}
        return ReportOptions(sections=usable, language=language,
                             bw_print=bw_print)

    dlg = dialog_cls(parent, available=available,
                     sections=remembered, specs=specs,
                     bw_print=bw_print if bw_print_offered else None)
    if dlg.exec() != QDialog.DialogCode.Accepted:
        return None
    opts = ReportOptions(
        sections=dlg.selected_sections(), language=language,
        bw_print=bool(bw_print_offered and dlg.bw_print()))
    # What was chosen is remembered of the sections there was a choice about:
    # one this measurement could not fill was not turned down, and the next
    # one of the kind may have it.
    not_offered = {sid for sid in remembered if available.get(sid, "")}
    chosen.sections = opts.sections | not_offered
    chosen.ask = not dlg.dont_ask()
    if bw_print_offered:
        chosen.bw_print = opts.bw_print
    return opts
