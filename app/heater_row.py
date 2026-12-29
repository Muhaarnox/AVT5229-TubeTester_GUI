"""The row of the preheat: what is read of the heater, and what has become of
its warm-up."""
from __future__ import annotations

import math

from PySide6.QtWidgets import QLabel, QProgressBar

from app.live_panel import OLD_READING_STYLE
from app.ui_theme import STYLE_PROGRESS_OLD
from i18n_setup import t

# ── module local constants ──
_WHOLE_PCT = 100
# A heater that reads by so much less than at the look before is on its way
# down: its supply falls by 0.65 V a second, and one that stands moves by a step.
_STANDS_WITHIN_V = 0.15


class HeaterRow:
    """One line - the last readings, and the state behind them - and the bar of
    a preheat that runs."""

    def __init__(self) -> None:
        self.line = QLabel()
        self.progress = QProgressBar()
        self.progress.setRange(0, _WHOLE_PCT)
        self._figures = t('heat.Live_Uh_Ih')
        self.state = t('heat.Not_started')
        # whether it shows readings of the heater
        self.reads = False
        # what the last look at the heater read, V
        self._stood_at = math.inf
        self._write()

    def _write(self) -> None:
        self.line.setText(f"{self._figures}  [{self.state}]")

    # ── the state ──

    def says(self, state: str, *, readings: bool = True) -> None:
        """The state of the warm-up behind the last readings of the heater, or
        behind none (``readings=False``) once it is switched off or another
        tube is chosen."""
        self.state = state
        if not readings:
            self._figures = t('heat.Live_Uh_Ih')
            self.reads = False
            self.forget_where_it_stood()
        self._write()

    def ends(self, state: str, *, readings: bool = True) -> None:
        """... of a preheat that does not run (any more): the bar is that of
        one that runs."""
        self.progress.setValue(0)
        self.says(state, readings=readings)

    # ── the readings ──

    def read(self, uh: float, ih: float) -> None:
        """What a preheat or a run has read of the heater, V and A."""
        self._figures = t('heat.Uh_Ih_live', uh=f"{uh:.2f}", ih=f"{ih:.3f}")
        self.reads = True
        self.is_old(False)
        self._write()

    def look(self, uh: float, ih: float) -> bool:
        """A reading of a heater nobody warms a tube up on: "not started" stood
        in the row over a tube at 6.3 V that had been warmed by hand or by a
        scan, and the last figures of a preheat over a heater changed since.
        One on its way down has been switched off, and the row says that
        already. Whether it is on."""
        goes_down = uh < self._stood_at - _STANDS_WITHIN_V
        self._stood_at = uh
        if goes_down:
            return False
        if not self.reads:
            self.says(t('heat.On'))
        self.read(uh, ih)
        return True

    def forget_where_it_stood(self) -> None:
        """The heater was switched off. (Still hot, it reads on for seconds: the
        next look tells.)"""
        self._stood_at = math.inf

    def is_old(self, old: bool) -> None:
        """The row holds readings too, and says "warm-up complete" of a heater
        nobody has heard of since."""
        self.line.setStyleSheet(OLD_READING_STYLE if old else "")
        self.progress.setStyleSheet(STYLE_PROGRESS_OLD if old else "")
