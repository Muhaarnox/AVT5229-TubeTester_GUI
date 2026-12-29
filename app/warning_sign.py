"""The sign of the warnings in the top row of the window."""
from __future__ import annotations

from typing import Dict, List, Optional

from PySide6.QtWidgets import QMessageBox, QToolButton, QWidget

from app.ui_theme import STYLE_WARNING_BOLD
from i18n_setup import t
from lm19.label_formats import warned

# ── module local constants ──
# Cap for the tooltip, so that a pathological start does not produce one of the
# size of the screen; the dialog of a click always shows everything.
_TOOLTIP_MAX_LINES = 12
# A corrupt folder of measurements warns once per file: the sign keeps the
# first of the start and says how many were left out.
_OF_THE_START_MAX = 30


class WarningSign(QToolButton):
    """What is wrong now, by its category: hidden while nothing is. The list
    stands in its tooltip, and whole in the dialog of a click."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.told: Dict[str, List[str]] = {}
        # the list of the warnings takes its place when there are some
        self.setToolTip(t('tip.Warnings_indicator'))
        self.setAutoRaise(True)
        self.setStyleSheet(STYLE_WARNING_BOLD)
        self.clicked.connect(self._show_them_all)
        self.hide()

    def tell(self, category: str, lines: List[str]) -> None:
        """What is wrong of this category now, in place of what was."""
        if lines:
            self.told[category] = list(lines)
        else:
            self.told.pop(category, None)
        everything = [line for of_one in self.told.values() for line in of_one]
        if not everything:
            self.hide()
            return
        self.setText(warned(str(len(everything))))
        shown = everything[:_TOOLTIP_MAX_LINES]
        if len(everything) > _TOOLTIP_MAX_LINES:
            shown.append("…")
        self.setToolTip("\n".join(shown))
        self.show()

    def tell_of_the_start(self, messages: List[str]) -> None:
        """The lines of the log (WARNING and above) of the start of the
        program."""
        kept = list(messages[:_OF_THE_START_MAX])
        if len(messages) > _OF_THE_START_MAX:
            kept.append(t("warnbar.More_suppressed", n=len(messages) - _OF_THE_START_MAX))
        self.tell("startup", kept)

    def _show_them_all(self) -> None:
        parts = []
        for category, lines in self.told.items():
            parts.append(t(f"warnbar.category_{category}"))
            parts.extend(f"  {warned(line)}" for line in lines)
        QMessageBox.warning(self.window(), t("warnbar.Dialog_title"),
                            "\n".join(parts) or t("warnbar.No_warnings"))
