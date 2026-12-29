"""The windings of the output transformer on the amplifier panel, and the load
they are read with - in the figures a datasheet prints.

A cathode winding is printed in one of three forms, and in one of them the load
beside it is that of the whole winding: the two figures are read together and
written together. What the rest of the program takes is the turns relative to
the anode winding and the impedance of the anode winding.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable, ContextManager, List, Mapping, Optional, Tuple

from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QWidget

from app.ui_theme import STYLE_MUTED_ITALIC
from app.widget_factory import make_double_spinbox
from i18n_setup import t
from lm19.amplifier import (
    CATHODE_FORM_ANODE_TURNS, CATHODE_FORM_IMPEDANCE, CATHODE_FORM_ORDER, CATHODE_FORM_TOTAL_TURNS,
    MAX_TOTAL_SHARE_PCT, TRANSFORMER_CIRCUITS, CathodeWinding, cathode_winding_at_load,
    resolve_cathode_winding,
)
from lm19.amplifier.constants import CIRCUIT_PP, CIRCUIT_SE
from lm19.constants import PERCENT

if TYPE_CHECKING:
    from lm19.optimizer import OptPoint

# ── module local constants ──
# Screen tap, % of the anode winding turns. Negative: the screen winding
# connected in anti-phase with the anode.
UL_TAP_MAX_PCT = 100.0
# The screen tap of a point of the optimizer goes into its field to a tenth
# of a per cent.
_POINT_TAP_DECIMALS = 1
# Cathode-winding field per printed form: (upper limit, unit suffix).
_CATHODE_SPIN_SETUP = {
    CATHODE_FORM_ANODE_TURNS: (200.0, " %"),
    CATHODE_FORM_IMPEDANCE: (100000.0, " Ω"),
    CATHODE_FORM_TOTAL_TURNS: (MAX_TOTAL_SHARE_PCT, " %"),
}
# i18n label of each form; the impedance form reads differently for a
# pair (cathode to cathode) and for a single valve.
_CATHODE_FORM_LABELS = {
    CATHODE_FORM_ANODE_TURNS: "amp.cathode_form_anode_turns",
    CATHODE_FORM_TOTAL_TURNS: "amp.cathode_form_total_turns",
}
_CATHODE_FORM_IMPEDANCE_PP = "amp.cathode_form_impedance_pp"
_CATHODE_FORM_IMPEDANCE_SE = "amp.cathode_form_impedance_se"
# The form selector may shrink to this many characters: its longest
# label must not set the width of the whole panel.
_CATHODE_FORM_MIN_CHARS = 8

# A field of the panel and what is to stand in it.
Place = Tuple[QDoubleSpinBox, float]


def _in_the_tap_field(share: float) -> float:
    """What the field of the tap holds of one given by a point of the
    optimizer, a share of the anode winding turns."""
    return round(share * PERCENT, _POINT_TAP_DECIMALS)


class WindingFields(QWidget):
    """The rows of the screen tap and of the cathode winding; the two circuits
    that have an output transformer share them."""

    def __init__(self, load_fields: Mapping[str, QDoubleSpinBox], *,
                 on_change: Callable[[], None], as_one_change: Callable[[], ContextManager[None]]) -> None:
        """``load_fields`` — the field of the load of each circuit;
        ``as_one_change`` — fields written inside it are one change of the
        stage, told by ``on_change`` once."""
        super().__init__()
        self._load_fields = load_fields
        self._on_change = on_change
        self._as_one_change = as_one_change
        self._circuit = CIRCUIT_SE
        # the form the figures of the fields are in
        self.form = CATHODE_FORM_ANODE_TURNS
        rows = QFormLayout(self)
        rows.setContentsMargins(0, 0, 0, 0)

        self.ul_tap_spin = make_double_spinbox(
            min_val=-UL_TAP_MAX_PCT, max_val=UL_TAP_MAX_PCT, value=0,
            step=5, suffix=" %",
            tooltip_key="amp.ul_tap_tip",
            on_change=self._on_windings_changed,
        )
        rows.addRow(t("amp.ul_tap"), self.ul_tap_spin)
        rows.addRow(t("amp.cathode_winding"), self._cathode_row())
        # The same winding in the other forms, the load the tube sees.
        self.windings_info_label = QLabel("")
        self.windings_info_label.setStyleSheet(STYLE_MUTED_ITALIC)
        self.windings_info_label.setWordWrap(True)
        rows.addRow(self.windings_info_label)

    def _cathode_row(self) -> QHBoxLayout:
        """The value as the datasheet prints it + the form it is printed in."""
        limit, suffix = _CATHODE_SPIN_SETUP[self.form]
        self.cathode_winding_spin = make_double_spinbox(
            min_val=0.0, max_val=limit, value=0.0,
            step=1.0, decimals=1, suffix=suffix,
            tooltip_key="amp.cathode_winding_tip",
            on_change=self._on_windings_changed,
        )
        self.cathode_form_combo = QComboBox()
        for form_id in CATHODE_FORM_ORDER:
            self.cathode_form_combo.addItem("", form_id)
        self.cathode_form_combo.setToolTip(t("amp.cathode_form_tip"))
        self.cathode_form_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cathode_form_combo.setMinimumContentsLength(_CATHODE_FORM_MIN_CHARS)
        self.cathode_form_combo.currentIndexChanged.connect(self._on_form_changed)
        row = QHBoxLayout()
        row.addWidget(self.cathode_winding_spin)
        row.addWidget(self.cathode_form_combo, 1)
        return row

    def set_circuit(self, circuit: str) -> None:
        """Another circuit is on the panel: with a load field of its own, and
        with an output transformer or without."""
        self._circuit = circuit
        self.setVisible(circuit in TRANSFORMER_CIRCUITS)
        impedance_key = (_CATHODE_FORM_IMPEDANCE_PP if circuit == CIRCUIT_PP
                         else _CATHODE_FORM_IMPEDANCE_SE)
        for index in range(self.cathode_form_combo.count()):
            form_id = self.cathode_form_combo.itemData(index)
            self.cathode_form_combo.setItemText(
                index, t(_CATHODE_FORM_LABELS.get(form_id, impedance_key)))
        self.tell_the_other_forms()

    # ── what the fields hold ──

    @property
    def load_field(self) -> QDoubleSpinBox:
        """The load field of the current circuit."""
        return self._load_fields[self._circuit]

    def cathode_winding(self) -> Optional[CathodeWinding]:
        """The cathode winding as entered, resolved against the load
        field of the current circuit; ``None`` for a circuit without an
        output transformer."""
        if self._circuit not in TRANSFORMER_CIRCUITS:
            return None
        return resolve_cathode_winding(self.form, self.cathode_winding_spin.value(), self.load_field.value())

    def screen_tap(self) -> float:
        """The tap as a share of the anode winding turns; 0 — there is none,
        or no transformer to have one."""
        return self.ul_tap_spin.value() / PERCENT if self._circuit in TRANSFORMER_CIRCUITS else 0.0

    def places_of(self, point: "OptPoint") -> List[Place]:
        """The fields of the load and of the windings, each with the figure
        ``point`` gives it - in the form they are read in."""
        load = self.load_field
        if self._circuit not in TRANSFORMER_CIRCUITS:
            return [(load, point.ra)]
        turns = point.cathode_winding
        return [
            (load, CathodeWinding(turns, point.ra).load_in(self.form)),
            (self.cathode_winding_spin, cathode_winding_at_load(
                turns, self.form, load.value()).value_in(self.form)),
            (self.ul_tap_spin, _in_the_tap_field(point.ul_tap))]

    # ── what is written into them ──

    def set_load(self, load_anode_kohm: float, cathode_winding: Optional[float] = None) -> None:
        """Write a load given as the impedance of the ANODE winding into
        the load field of the current circuit, the way that field is
        read (in the share-of-total form it holds the whole winding).

        The cathode winding keeps its turns: in the ohmic form its
        figure is rewritten for the new load. Left as typed it would
        mean other turns next to another load, and the stage on the
        panel would not be the one the load was computed for.

        ``cathode_winding`` — turns relative to the anode winding to
        set together with the load (an optimizer point brings its own,
        zero included); ``None`` keeps the winding of the panel. Ignored
        for a circuit without an output transformer.
        """
        winding = self.cathode_winding()
        if winding is None:
            # as precisely as the field holds it: a load found by a
            # tool sits on an edge often enough for a coarser rounding
            # to give another stage
            self.load_field.setValue(load_anode_kohm)
            return
        gamma = (winding.gamma if cathode_winding is None
                 else max(0.0, float(cathode_winding)))
        with self._as_one_change():
            self.load_field.setValue(CathodeWinding(gamma, load_anode_kohm).load_in(self.form))
            # the figure of these turns next to the load the field now
            # holds
            self.cathode_winding_spin.setValue(cathode_winding_at_load(
                gamma, self.form, self.load_field.value()).value_in(self.form))

    def set_screen_tap(self, share: float) -> None:
        """Write the tap of a point into its field - as ``places_of`` looks
        for it there."""
        self.ul_tap_spin.setValue(_in_the_tap_field(share))

    def _on_form_changed(self) -> None:
        """Another printed form selected: keep the winding, rewrite the
        numbers (the cathode value, and the load when it starts or stops
        meaning the whole winding)."""
        new_form = self.cathode_form_combo.currentData()
        if new_form is None or new_form == self.form:
            return
        winding = self.cathode_winding()
        self.form = new_form
        limit, suffix = _CATHODE_SPIN_SETUP[new_form]
        with self._as_one_change():
            self.cathode_winding_spin.setMaximum(limit)
            self.cathode_winding_spin.setSuffix(suffix)
            if winding is not None and winding.gamma > 0.0:
                self.cathode_winding_spin.setValue(winding.value_in(new_form))
                self.load_field.setValue(winding.load_in(new_form))
            self.tell_the_other_forms()

    def _on_windings_changed(self) -> None:
        self.tell_the_other_forms()
        self._on_change()

    def tell_the_other_forms(self) -> None:
        """The entered winding in every form + what it does to the load."""
        winding = self.cathode_winding()
        if winding is None or winding.gamma <= 0.0:
            self.windings_info_label.setText("")
            self.windings_info_label.setVisible(False)
            return
        self.windings_info_label.setText(t(
            "amp.windings_info",
            turns=f"{winding.anode_turns_pct:.1f}",
            ohms=f"{winding.impedance_ohm:.0f}",
            total=f"{winding.total_turns_pct:.1f}",
            anode=f"{winding.load_anode_kohm:.2f}",
            tube=f"{winding.load_tube_kohm:.2f}",
            beta=f"{winding.beta:.3f}",
        ))
        self.windings_info_label.setVisible(True)
