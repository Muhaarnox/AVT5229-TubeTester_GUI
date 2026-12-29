"""Whose card the stage of the amplifier panel is held to.

The tube chosen in the window is the one of the NEXT run; the stage is of the
tube its data were measured on. The limits, the operating point and the load a
card gives go into the panel with the tube of the stage, and the card of
another one waits until there is nothing left to compute the stage on.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable, List, Optional, Tuple

from PySide6.QtCore import QSignalBlocker

from app.main_window_settings import DEFAULT_PA_MAX_W
from i18n_setup import t
from lm19.config import LampConfig, find_lamp

if TYPE_CHECKING:
    from app.stage_of_the_panel import StageOfThePanel
    from app.widget_factory import FilledFields


class CardOfTheStage:
    """The card the panel is filled from, and the one that waits for it."""

    def __init__(self, stage: "StageOfThePanel", filled: "FilledFields", *,
                 lamps: Callable[[], List[LampConfig]], chosen_tube: Callable[[], str],
                 scan_in_progress: Callable[[], bool],
                 warn: Callable[[str, List[str]], None]) -> None:
        """``filled`` — what the cards have put into the fields of the page;
        ``chosen_tube`` — the tube of the next run; ``warn`` — the warnings of
        a category, for the sign of the window."""
        self._stage = stage
        self._filled = filled
        self._lamps = lamps
        self._chosen_tube = chosen_tube
        self._scan_in_progress = scan_in_progress
        self._warn = warn
        # The tube the stage is of; the one whose limits it is held to
        # (another where the first is not known); the one chosen for the next
        # run whose card waits for the stage to be free.
        self._tube = ""
        self.held_to = ""
        self._waiting = ""
        # the load the card of the tube of the stage has put into its field,
        # and what stood there before; None — that card gives none
        self._load: Optional[Tuple[float, float]] = None

    def chosen_card(self) -> Optional[LampConfig]:
        """The card of the tube chosen for the next run."""
        return find_lamp(self._lamps(), self._chosen_tube())

    # ── the limits ──

    def hold_the_analysis(self) -> bool:
        """Give the analysis the dissipation limit of the tube it
        analyses; whether another one was put in.

        The lamp selector says what the next run is armed for; the
        series analysed may be a scan of another tube or a measurement
        shown from Compare. A series whose tube type is not known keeps
        the limit of the selected tube, and the warning indicator says
        so. The limit stays the user's to edit: it is put in only when
        the tube analysed changes.
        """
        sid = self._stage.panel.selected_series_id() or 0
        lamp = self._stage.lamp_of_series(sid)
        unknown = lamp is None and sid != 0
        if unknown:
            label = self._stage.plots.series_name(sid) or str(sid)
            self._warn("limits", [t(
                "warnbar.Limits_unknown_tube", series=label,
                lamp=self._chosen_tube())])
        else:
            self._warn("limits", [])
        if lamp is not None:
            # the stage is of this tube from now on
            self._tube = lamp.tube_type
            if self._waiting == lamp.tube_type:
                self._waiting = ""
        else:
            lamp = self.chosen_card()
        if lamp is None or lamp.tube_type == self.held_to:
            return False
        self._hold_to(lamp)
        return True

    def _hold_to(self, lamp: LampConfig) -> None:
        """The limits of ``lamp`` go into the panel (without starting an
        analysis: the one that asks for them goes on)."""
        self.held_to = lamp.tube_type
        panel = self._stage.panel
        with QSignalBlocker(panel.pa_max_spin):
            panel.pa_max_spin.setValue(lamp.pa_max if lamp.pa_max is not None
                                       else DEFAULT_PA_MAX_W)
        panel.take_the_card(lamp)
        self._filled.note_of(panel.limit_fields())

    # ── a card that has changed in the file ──

    def forget_the_limits_of(self, tube_type: str) -> None:
        """The card of a tube is read anew: where the analysis is held to its
        limits, they are read from it again."""
        if self.held_to == tube_type:
            self.held_to = ""

    def take_its_changed_card(self, before: List[LampConfig]) -> bool:
        """... and of a stage that is of another tube than the one chosen: the
        limits of the card its analysis is held to, where they read otherwise
        than in the cards ``before``. Whether they do."""
        tube = self.held_to
        card = find_lamp(self._lamps(), tube) if tube else None
        if card is None or tube == self._chosen_tube() or card == find_lamp(before, tube):
            return False
        self._filled.anew(lambda: self._hold_to(card))
        return True

    # ── the operating point and the load ──

    def take_the_tube_chosen(self, lamp: LampConfig) -> bool:
        """Another tube is chosen for the next run. The stage belongs to the
        tube it is computed on, or to the one whose scan is bringing its data:
        the card of another waits until there is nothing left to compute
        (:meth:`let_the_waiting_one_in`). Whether the limits of the analysis
        are other ones now."""
        if not self._stage.engine.has_data and not self._scan_in_progress():
            self._put_on_the_stage(lamp)
            return False
        self._waiting = "" if lamp.tube_type == self._tube else lamp.tube_type
        # (a series of a tube that is not known is held by the limits of the
        # one chosen, and the figures are judged by them)
        return self.hold_the_analysis()

    def let_the_waiting_one_in(self) -> None:
        """Nothing is left to compute the stage on: the card of the tube
        chosen meanwhile goes to it, as it would have when it was chosen —
        unless another tube is being scanned: the stage is that one's."""
        if not self._waiting or (
                self._scan_in_progress()
                and self._waiting != self._stage.plots.scan_tube_type):
            return
        lamp = find_lamp(self._lamps(), self._waiting)
        self._waiting = ""
        if lamp is not None:
            self._put_on_the_stage(lamp)

    def _put_on_the_stage(self, lamp: LampConfig) -> None:
        """The stage a tube is specified at, and its limits, go into the
        amplifier panel — the single source of the working line."""
        self._waiting, self._tube = "", lamp.tube_type
        self._hold_to(lamp)
        panel = self._stage.panel
        self._put_the_load(lamp)
        if lamp.ua > 0:
            panel.ub_spin.setValue(lamp.ua)
        # a zero bias is that of the card too (the triode of an ECL82): left
        # out, the panel would keep the bias of the lamp before
        panel.ug1_spin.setValue(lamp.ug1)
        self._filled.note_of(panel.card_fields())

    def _put_the_load(self, lamp: LampConfig) -> None:
        """The load of the stage a tube is specified in. Few cards give one: a
        load a card has put there leaves with it — the field goes back to what
        stood there — and the user's own stays."""
        field = self._stage.panel.ra_spin
        if self._load is not None:
            put_there, stood_there = self._load
            if field.value() == put_there:
                field.setValue(stood_there)
        self._load = None
        if lamp.ra:
            stood_there = field.value()
            field.setValue(lamp.ra)
            self._load = (field.value(), stood_there)
