"""The plan of a Health test: the fields it is set in, what the card of a tube
or a stored test puts there, and what is to be said of it before it runs."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Dict, Iterator, List, Optional, Sequence, Set, Union

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QGroupBox, QHBoxLayout, QLabel, QPushButton, QRadioButton,
    QVBoxLayout, QWidget,
)

from app.health_columns import emission_scale_text
from app.health_history import connection_word, off_hold_text, operating_point_text, reference_no_values_line
from app.ui_theme import (
    STYLE_INPUT_ERROR, STYLE_INPUT_WARN, STYLE_STATUS_ERROR, STYLE_STATUS_OK, STYLE_STATUS_WARN, apply_tight,
)
from app.widget_factory import make_double_spinbox, make_int_spinbox
from i18n_setup import t
from lm19.calibration import SET_LIMITS
from lm19.config import DEFAULT_LIMITS, LampConfig
from lm19.constants import PERCENT, S_PER_MIN, TOPOLOGY_TRIODE_CONNECTED
from lm19.health import (
    CENTER_SHIFTED,
    EMISSION_MODE_SINGLE,
    EMISSION_MODE_SWEEP,
    AnodePower,
    compute_shifted_r_center,
    compute_shifted_sg2_center,
    default_deltas,
    index_can_be_carried,
    plan_anode_power,
    r_step_top,
    reference_gap,
    step_of_s,
)
from lm19.health_config import EMISSION_SCALE_HEATER, EMISSION_SCALE_WITHIN
from lm19.health_hold import HOLD_PA_PCT_KEY, HOLD_S_KEY, held_for
from lm19.health_planning import beyond_the_tester, compute_planned_steps
from lm19.health_refs import REFERENCE_NO_VALUES_KEY, REFERENCE_SCREEN_AWAY_KEY
from lm19.health_targets import HeldStep, steps_of_a_plan
from lm19.protocol import UA_RESOLUTION_V, UG1_RESOLUTION_V, UG2_RESOLUTION_V

if TYPE_CHECKING:
    from app.app_context import AppContext
    from lm19.app_config import AppConfig

# ── module local constants ──
# Ordered so the combo index maps to a code without a parallel list; the
# codes themselves come from the owning registry in lm19/health.py.
EMISSION_MODE_ITEMS = (
    (EMISSION_MODE_SINGLE, "health.Emission_mode_single"),
    (EMISSION_MODE_SWEEP, "health.Emission_mode_sweep"),
)
# Mode code -> i18n key of the tooltip its list item carries; a bijection
# with lm19.health.EMISSION_MODES is pinned.
EMISSION_MODE_TIP_KEYS = {
    EMISSION_MODE_SINGLE: "tip.Health_emission_mode_single",
    EMISSION_MODE_SWEEP: "tip.Health_emission_mode_sweep",
}
# The points S, R and K are taken by, unless the user asks for more.
_POINTS = 5
# The longest a tube is held at its point before it is read, and a step of it, s;
# a step of the anode power it is held under, %.
_LONGEST_HOLD_S, _STEP_OF_THE_HOLD_S = 1800, 30
_STEP_OF_ITS_POWER_PCT = 5
# Between what stands in one row and has nothing to do with each other.
_GAP_PX = 8


def plan_delta_tooltip(key: str, pct: float, step_v: float, least_v: float, most_v: float) -> str:
    """A delta spinbox's tooltip with the numbers its default is made of.

    *pct* is the configured share of the operating-point voltage, *least_v*
    and *most_v* what the default is held between, *step_v* the instrument
    resolution it is rounded to; typed into the translation, any of them would
    drift from the value actually used.
    """
    return t(key, pct=f"{pct:g}", step=f"{step_v:g}", least=f"{least_v:g}", most=f"{most_v:g}")


def emission_mode_item_tooltip(code: str, cfg: AppConfig) -> str:
    """What one emission mode is for and how to read its result.

    The numbers the text quotes — the ratio thresholds a single point is
    read by, the sweep's time budget — come from *cfg*: typed into a
    translation they would keep describing the shipped defaults.
    """
    head = t(EMISSION_MODE_TIP_KEYS[code],
             budget=f"{cfg.health_emission_sweep_max_total_s / S_PER_MIN:g}")
    if code == EMISSION_MODE_SINGLE:
        return "\n".join((head, emission_scale_text(cfg)))
    return head


def _power_of_the_plan(power: AnodePower) -> str:
    """How near the plan stands to the anode rating, and which tube is over it
    there: one like the reference, or how much stronger it has to be."""
    figures = dict(pct=f"{power.pct:.0f}", pa=f"{power.pa_w:.2f}", pa_max=f"{power.pa_max_w:.2f}")
    if power.pct >= PERCENT:
        text = t("health.Plan_warn_over_pa_max", **figures)
    else:
        margin = max(1.0, PERCENT * (PERCENT / power.pct - 1.0))
        text = t("health.Plan_warn_near_pa_max", margin=f"{margin:.0f}", **figures)
    return text + " " + t("health.Plan_power_estimated") if power.estimated else text


def _holds(field: QDoubleSpinBox, value: float) -> bool:
    """Whether the field stands at what has been put there, as near as it shows it."""
    return round(field.value(), field.decimals()) == round(value, field.decimals())


def _row(*what: Union[QWidget, str, int]) -> QHBoxLayout:
    """Widgets side by side, a text for a label of it, a number for a gap."""
    row = QHBoxLayout()
    for thing in what:
        if isinstance(thing, int):
            row.addSpacing(thing)
        else:
            row.addWidget(QLabel(thing) if isinstance(thing, str) else thing)
    row.addStretch(1)
    return row


class PlanBox(QGroupBox):
    """The voltages of a test, the steps around them and how it is made, with
    what is to be said of them beside. Which tube is tested, and what it is
    compared with, the tab knows."""

    # its steps are others, and it is to be judged anew
    changed = Signal()
    # these fields of it took what the card of the tube has for another connection
    filled = Signal(object)

    def __init__(self, ctx: AppContext) -> None:
        super().__init__(t("health.Plan_settings"))
        self._ctx = ctx
        # the tube whose card has filled it, and the fields of its point that hold
        # what the card gives: one that is typed into is the user's from then on
        self._lamp: Optional[LampConfig] = None
        self._as_the_card_has_it: Set[QDoubleSpinBox] = set()
        self._is_being_filled = False
        # (stands in another box, among what a test is asked to do)
        self.emission_enabled = QCheckBox(t("health.Emission_enabled"))
        self.emission_enabled.setChecked(True)
        self.emission_enabled.setToolTip(t("tip.Health_emission_enabled"))
        cfg = ctx.get_app_config()
        rows = QVBoxLayout(self)
        apply_tight(rows)
        rows.addLayout(self._row_of_the_point(cfg))
        rows.addLayout(self._row_of_the_screen())
        rows.addLayout(self._row_of_the_deltas(cfg))
        rows.addLayout(self._row_of_the_points())
        rows.addLayout(self._row_of_the_accuracy(cfg))
        rows.addLayout(self._row_of_what_is_said())
        # the fields a warning is marked on, and the offset of the screen
        self._numbers = (
            self.ua_target, self.ug1_target, self.ug2_target,
            self.delta_ua, self.delta_ug1, self.delta_ug2,
            self.points, self.repeats, self.emission_ratio, self.ug2_offset, self.hold_s, self.hold_pa,
        )
        for field in (self.ua_target, self.ug1_target, self.ug2_target,
                      self.delta_ua, self.delta_ug1, self.delta_ug2):
            field.valueChanged.connect(lambda *_, of=field: self._on_typed(of))
        for field in self._numbers:
            field.valueChanged.connect(lambda *_: self.changed.emit())
        self.emission_mode.currentIndexChanged.connect(lambda *_: self.changed.emit())
        self.ug2_track_radio.toggled.connect(self._on_ug2_mode_toggled)
        self.emission_enabled.toggled.connect(self._on_emission_toggled)
        self.hold.toggled.connect(self._on_hold_toggled)

    # ── its fields ──

    def _row_of_the_point(self, cfg: AppConfig) -> QHBoxLayout:
        """The operating point, how long the tube stands there before it is read,
        and up to what anode power it is kept there."""
        self.ua_target = make_double_spinbox(
            min_val=0.0, max_val=1000.0, value=0.0,
            step=1.0, decimals=1, tooltip_key="tip.Health_plan_ua_target",
        )
        self.ug1_target = make_double_spinbox(
            min_val=-100.0, max_val=0.0, value=0.0,
            step=0.1, decimals=2, tooltip_key="tip.Health_plan_ug1_target",
        )
        self.ug2_target = make_double_spinbox(
            min_val=0.0, max_val=1000.0, value=0.0,
            step=1.0, decimals=1, tooltip_key="tip.Health_plan_ug2_target",
        )
        self._ug2_label = QLabel(t("common.Ug2"))
        of_the_screen = f"{cfg.health_op_hold_pig2_pct:g}"
        self.hold = QCheckBox(t("health.Plan_hold"))
        self.hold.setToolTip(t("tip.Health_plan_hold", screen=of_the_screen))
        self.hold_s = make_int_spinbox(
            min_val=1, max_val=_LONGEST_HOLD_S, value=max(1, round(cfg.health_op_hold_s)), step=_STEP_OF_THE_HOLD_S,
            suffix=t("health.Plan_hold_unit"),
        )
        self.hold_s.setToolTip(t("tip.Health_plan_hold_s", default=f"{cfg.health_op_hold_s:g}"))
        # (over the power the test itself is ended at it would do nothing)
        most = max(PERCENT, float(cfg.health_pa_safety_pct))
        self.hold_pa = make_double_spinbox(
            min_val=PERCENT, max_val=most, value=float(cfg.health_op_hold_pa_pct), step=_STEP_OF_ITS_POWER_PCT,
            decimals=0, prefix=t("health.Plan_hold_pa"), suffix=" %",
        )
        self.hold_pa.setToolTip(t("tip.Health_plan_hold_pa", most=f"{most:g}", screen=of_the_screen,
                                  default=f"{cfg.health_op_hold_pa_pct:g}"))
        for field in (self.hold_s, self.hold_pa):
            field.setEnabled(False)
        return _row(t("health.OP_short"), t("common.Ua"), self.ua_target, t("common.Ug1"), self.ug1_target,
                    self._ug2_label, self.ug2_target, _GAP_PX, self.hold, self.hold_s, self.hold_pa)

    def _row_of_the_screen(self) -> QHBoxLayout:
        """Whether the screen has a voltage of its own or follows the anode."""
        self.ug2_mode_group = QButtonGroup(self)
        self.ug2_independent_radio = QRadioButton(t("health.Ug2_independent"))
        self.ug2_track_radio = QRadioButton(t("health.Ug2_track_ua"))
        self.ug2_independent_radio.setChecked(True)
        self.ug2_mode_group.addButton(self.ug2_independent_radio, 0)
        self.ug2_mode_group.addButton(self.ug2_track_radio, 1)
        self.ug2_independent_radio.setToolTip(t("tip.Health_ug2_independent"))
        self.ug2_track_radio.setToolTip(t("tip.Health_ug2_track_ua"))
        self.ug2_offset = make_double_spinbox(
            min_val=-100, max_val=100, value=0,
            decimals=1, tooltip_key="tip.Health_ug2_offset",
        )
        self.ug2_offset.setEnabled(False)
        self._ug2_mode_label = QLabel(t("health.Ug2_mode"))
        self._ug2_offset_label = QLabel(t("health.Ug2_offset"))
        return _row(self._ug2_mode_label, self.ug2_independent_radio, self.ug2_track_radio,
                    self._ug2_offset_label, self.ug2_offset)

    def _row_of_the_deltas(self, cfg: AppConfig) -> QHBoxLayout:
        """How far from the point its steps go. The tooltips quote the default
        share (configuration) and the rounding step (instrument resolution)
        the plan defaults are computed with."""
        self.delta_ua = make_double_spinbox(
            min_val=UA_RESOLUTION_V * 5, max_val=100.0, value=0.0,
            step=UA_RESOLUTION_V, decimals=0,
        )
        self.delta_ua.setToolTip(plan_delta_tooltip(
            "tip.Health_plan_delta_ua", cfg.health_delta_pct, UA_RESOLUTION_V,
            cfg.health_delta_ua_min_v, cfg.health_delta_ua_max_v))
        self.delta_ug1 = make_double_spinbox(
            min_val=UG1_RESOLUTION_V * 2, max_val=10.0, value=0.0,
            step=UG1_RESOLUTION_V, decimals=2,
        )
        self.delta_ug1.setToolTip(plan_delta_tooltip(
            "tip.Health_plan_delta_ug1", cfg.health_delta_pct, UG1_RESOLUTION_V,
            cfg.health_delta_ug1_min_v, cfg.health_delta_ug1_max_v))
        self.delta_ug2 = make_double_spinbox(
            min_val=UG2_RESOLUTION_V * 5, max_val=100.0, value=0.0,
            step=UG2_RESOLUTION_V, decimals=0,
        )
        self.delta_ug2.setToolTip(plan_delta_tooltip(
            "tip.Health_plan_delta_ug2", cfg.health_delta_ug2_pct, UG2_RESOLUTION_V,
            cfg.health_delta_ug2_min_v, cfg.health_delta_ug2_max_v))
        # of a screen with a voltage of its own
        self._of_the_delta_ug2 = (QLabel(t("common.Ug2")), self.delta_ug2, QLabel(t("common.V")))
        return _row(t("health.Delta_symbol"), t("common.Ua"), self.delta_ua, t("common.V"), _GAP_PX,
                    t("common.Ug1"), self.delta_ug1, t("common.V"), _GAP_PX, *self._of_the_delta_ug2)

    def _row_of_the_points(self) -> QHBoxLayout:
        self.points = make_int_spinbox(
            min_val=5, max_val=21, value=_POINTS, step=2,
            tooltip_key="tip.Health_plan_points",
        )
        self.repeats = make_int_spinbox(
            min_val=1, max_val=50, value=5,
            tooltip_key="tip.Health_plan_repeats",
        )
        self.emission_ratio = make_double_spinbox(
            min_val=0.1, max_val=1.0, value=0.0,
            step=0.01, decimals=2,
        )
        self.emission_ratio.setToolTip(t(
            "tip.Health_plan_emission_ratio", scale=f"{EMISSION_SCALE_HEATER:.2f}", within=f"{EMISSION_SCALE_WITHIN:.2f}"))
        self._emission_label = QLabel(t("health.Plan_emission_ratio"))
        return _row(t("health.SRK_short"), t("health.Plan_points"), self.points, _GAP_PX,
                    t("common.N"), self.repeats, _GAP_PX, self._emission_label, self.emission_ratio)

    def _row_of_the_accuracy(self, cfg: AppConfig) -> QHBoxLayout:
        self.emission_mode = QComboBox()
        for index, (code, key) in enumerate(EMISSION_MODE_ITEMS):
            self.emission_mode.addItem(t(key), code)
            # Hovering a mode in the open list explains that mode in detail;
            # the combo's own tooltip says what the choice is for.
            self.emission_mode.setItemData(
                index, emission_mode_item_tooltip(code, cfg),
                Qt.ItemDataRole.ToolTipRole)
        self.emission_mode.setToolTip(t("tip.Health_plan_emission_mode"))
        self.bias_servo = QCheckBox(t("health.Plan_bias_servo"))
        self.bias_servo.setToolTip(t("tip.Health_plan_bias_servo"))
        return _row(t("health.Plan_emission_mode"), self.emission_mode, _GAP_PX, self.bias_servo)

    def _row_of_what_is_said(self) -> QHBoxLayout:
        self.reset_btn = QPushButton(t("health.Plan_apply_from_lamp"))
        self.reset_btn.setToolTip(t("tip.Health_plan_apply_from_lamp"))
        self.validation_label = QLabel("")
        self.validation_label.setWordWrap(True)
        # what does not fit is cut off below, not from both ends
        self.validation_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        row = QHBoxLayout()
        row.addWidget(self.reset_btn)
        row.addWidget(self.validation_label, 1)
        return row

    @property
    def is_tied(self) -> bool:
        """The screen follows the anode."""
        return self.ug2_track_radio.isChecked()

    def _on_ug2_mode_toggled(self, tied: bool) -> None:
        self.ug2_offset.setEnabled(tied)
        self.ug2_target.setEnabled(not tied)
        self.delta_ug2.setEnabled(not tied)
        for widget in self._of_the_delta_ug2:
            widget.setVisible(not tied)
        if self._lamp is not None and not self._is_being_filled:
            self._go_over_to(self._lamp, tied)
        self.changed.emit()

    def _go_over_to(self, lamp: LampConfig, tied: bool) -> None:
        """The point the card gives for the connection just chosen, in the place
        of the one it gives for the other: at the -7.3 V of its pentode an EL84
        wired as a triode draws half as much again as at the -9.2 V of its triode,
        and is over its rating. What the user has set by hand stays, a voltage
        with its step."""
        there, put = self._of_the_card(lamp, tied), []
        with self._being_filled():
            for volts, step in ((self.ua_target, self.delta_ua), (self.ug1_target, self.delta_ug1),
                                (self.ug2_target, self.delta_ug2)):
                if volts in self._as_the_card_has_it:
                    put += [field for field in (volts, step) if field in self._as_the_card_has_it]
            for field in put:
                field.setValue(there[field])
        self.filled.emit(put)

    def _on_typed(self, field: QDoubleSpinBox) -> None:
        """(By the user, or put back for the user: what the card puts there
        comes while the plan is being filled.)"""
        if not self._is_being_filled:
            self._as_the_card_has_it.discard(field)

    def _on_hold_toggled(self, held: bool) -> None:
        for field in (self.hold_s, self.hold_pa):
            field.setEnabled(held)
        self.changed.emit()

    def _on_emission_toggled(self, checked: bool) -> None:
        self._emission_label.setVisible(checked)
        self.emission_ratio.setVisible(checked)
        self.changed.emit()

    def show_fields_of(self, lamp: LampConfig) -> None:
        """A triode has no screen to be set."""
        has_a_screen = not lamp.is_triode
        for widget in (self._ug2_label, self.ug2_target, self._ug2_mode_label, self.ug2_independent_radio,
                       self.ug2_track_radio, self._ug2_offset_label, self.ug2_offset):
            widget.setVisible(has_a_screen)
        for widget in self._of_the_delta_ug2:
            widget.setVisible(has_a_screen and not self.is_tied)

    # ── what is put there ──

    @contextmanager
    def _being_filled(self) -> Iterator[None]:
        """What is put there meanwhile is a whole plan: a connection changed in
        it brings nothing of the card with it."""
        self._is_being_filled = True
        try:
            yield
        finally:
            self._is_being_filled = False

    def _of_the_card(self, lamp: LampConfig, tied: bool) -> Dict[QDoubleSpinBox, float]:
        """The point the card of ``lamp`` gives for its connection - with
        ``tied``, the screen on the anode - and the steps around it (a card
        without a point for that one: those of the tube)."""
        cfg = self._ctx.get_app_config()
        point = (lamp.nominal_for(TOPOLOGY_TRIODE_CONNECTED) if tied
                 else None)
        # (a card may name a point over what the tester gives: the plan stands
        # as near to it as a test can, and says that it is another one)
        ua = min(float(point.ua if point is not None else lamp.ua), lamp.ua_reach)
        ug1 = float(point.ug1) if point is not None else float(lamp.ug1)
        if lamp.is_triode:
            ug2 = 0.0
        else:
            ug2 = ua if point is not None else float(lamp.ug2)
        delta_ua, delta_ug1, delta_ug2 = default_deltas(cfg, ua, ug1, ug2)
        return {self.ua_target: ua, self.ug1_target: ug1, self.ug2_target: ug2,
                self.delta_ua: delta_ua, self.delta_ug1: delta_ug1, self.delta_ug2: delta_ug2}

    def fill_from(self, lamp: LampConfig, tied: bool = False) -> None:
        """The catalogue plan of ``lamp``, with ``tied`` that of the triode
        connection; what no card tells of is as the configuration has it."""
        cfg = self._ctx.get_app_config()
        tied = tied and not lamp.is_triode
        self._lamp, of_the_card = lamp, self._of_the_card(lamp, tied)
        self._as_the_card_has_it = set(of_the_card)
        with self._being_filled():
            for field, value in of_the_card.items():
                field.setValue(value)
            self.points.setValue(_POINTS)
            self.repeats.setValue(int(cfg.health_ia_samples))
            self.emission_ratio.setValue(float(cfg.health_emission_uh_ratio))
            self.emission_mode.setCurrentIndex(
                max(0, self.emission_mode.findData(str(cfg.health_emission_mode_default))))
            self.bias_servo.setChecked(bool(cfg.health_bias_servo_enabled_default))
            self._set_the_hold(cfg.health_op_hold_s, bool(cfg.health_op_hold_enabled_default), None)
            (self.ug2_track_radio if tied else self.ug2_independent_radio).setChecked(True)
            self.ug2_offset.setValue(0.0)

    def _set_the_hold(self, seconds: float, held: bool, pa_pct: Optional[float]) -> None:
        """(A hold of none is no hold: the field keeps the seconds the next one
        will have.) *pa_pct* - the anode power the tube is held under, % of its
        rating; None - as the configuration has it."""
        if seconds > 0:
            self.hold_s.setValue(round(seconds))
        self.hold_pa.setValue(float(self._ctx.get_app_config().health_op_hold_pa_pct if pa_pct is None else pa_pct))
        self.hold.setChecked(held and seconds > 0)

    def load(self, plan: Dict) -> None:
        """The plan of a stored test. Where it stands at the point of the card,
        its fields are the card's again."""
        with self._being_filled():
            self._load(plan)
        if self._lamp is not None:
            self._as_the_card_has_it = {field for field, value in self._of_the_card(self._lamp, self.is_tied).items()
                                        if _holds(field, value)}

    def _load(self, plan: Dict) -> None:
        """(Whole, and nothing of a card in it.)

        A value the record holds as none (``null`` — a δUg2 of a tube
        without a screen of its own) leaves its field as it is: the plan
        is loaded whole, not up to the first empty value. What a record of
        an older version does not speak of it was tested without: no servo,
        no hold, one step of the emission. (Left as the plan before had them,
        the second test of a lamp went to another pool than the first.)"""
        point, srk, emission = plan.get("op") or {}, plan.get("srk") or {}, plan.get("emission") or {}
        for values, key, field, kind in (
                (point, "ua", self.ua_target, float),
                (point, "ug1", self.ug1_target, float),
                (point, "ug2", self.ug2_target, float),
                (srk, "delta_ua", self.delta_ua, float),
                (srk, "delta_ug1", self.delta_ug1, float),
                (srk, "delta_ug2", self.delta_ug2, float),
                (srk, "points", self.points, int),
                (srk, "repeats", self.repeats, int),
                (emission, "uh_ratio", self.emission_ratio, float)):
            if values.get(key) is not None:
                field.setValue(kind(values[key]))
        if emission.get("enabled") is not None:
            self.emission_enabled.setChecked(bool(emission["enabled"]))
        mode = self.emission_mode.findData(str(emission.get("mode") or EMISSION_MODE_SINGLE))
        if mode >= 0:
            self.emission_mode.setCurrentIndex(mode)
        self.bias_servo.setChecked(bool((plan.get("bias_servo") or {}).get("enabled")))
        self._set_the_hold(float(point.get(HOLD_S_KEY) or 0.0), True, point.get(HOLD_PA_PCT_KEY))
        if plan.get("ug2_track_ua", False):
            self.ug2_track_radio.setChecked(True)
            self.ug2_offset.setValue(float(plan.get("ug2_offset") or 0.0))
        else:
            self.ug2_independent_radio.setChecked(True)

    # ── what is planned ──

    def measurement_plan(self, lamp: LampConfig, an: int) -> Dict:
        """The plan as the test takes it and its record keeps it: of *lamp*,
        on its section *an*."""
        tied = self.is_tied and not lamp.is_triode
        return {
            "an": an,
            "ug2_track_ua": tied,
            "ug2_offset": float(self.ug2_offset.value()) if tied else 0.0,
            "op": {
                "ua": float(self.ua_target.value()),
                "ug1": float(self.ug1_target.value()),
                "ug2": 0.0 if lamp.is_triode else float(self.ug2_target.value()),
                "uh": float(lamp.uh),
                "ih": float(lamp.ih),
                HOLD_S_KEY: float(self.hold_s.value()) if self.hold.isChecked() else 0.0,
                HOLD_PA_PCT_KEY: float(self.hold_pa.value()),
            },
            "srk": {
                "delta_ua": float(self.delta_ua.value()),
                "delta_ug1": float(self.delta_ug1.value()),
                "delta_ug2": float(self.delta_ug2.value()),
                "points": int(self.points.value()),
                "repeats": int(self.repeats.value()),
            },
            "emission": {
                "uh_ratio": float(self.emission_ratio.value()),
                "mode": str(self.emission_mode.currentData()),
            },
            "bias_servo": {
                "enabled": bool(self.bias_servo.isChecked()),
            },
        }

    def steps(self, lamp: LampConfig, an: int) -> List[Dict]:
        """The steps the test will take."""
        cfg = self._ctx.get_app_config()
        return compute_planned_steps(
            plan=self.measurement_plan(lamp, an),
            lamp=lamp,
            emission_enabled=self.emission_enabled.isChecked(),
            uh_ratio_default=cfg.health_emission_uh_ratio,
            cfg=cfg,
        )

    # ── what is to be said of it ──

    def check(self, lamp: Optional[LampConfig], an: int, reference: Optional[Dict]) -> bool:
        """Judge the plan for *lamp* against the *reference* its test will be
        compared with (None, both of them: a tube without a card), mark the
        fields concerned and say why beside them. Returned is whether a test
        may go by it."""
        for field in self._numbers:
            field.setStyleSheet("")
        errors = self._deltas_out_of_place()
        steps = self.steps(lamp, an) if lamp and not errors else []
        errors += self._voltages_beyond_the_tester(steps)
        warnings = self._steps_not_around_the_point(lamp, steps, an)
        if lamp and reference is not None:
            plan = self.measurement_plan(lamp, an)
            warnings += self._not_as_the_reference(plan, lamp, reference)
            # said before anything else: it is the tube that pays
            warnings = self._power_near_the_rating(plan, lamp, reference) + warnings
        if errors:
            self._say(STYLE_STATUS_ERROR, errors)
        elif warnings:
            self._say(STYLE_STATUS_WARN, warnings, heading=t("health.Plan_valid"))
        else:
            self._say(STYLE_STATUS_OK, [t("health.Plan_valid")])
        return not errors

    @staticmethod
    def _mark(style: str, *fields: QWidget) -> None:
        for field in fields:
            field.setStyleSheet(style)

    def _target_of(self, output: str) -> QWidget:
        """The field that sets the voltage *output* of the point."""
        return {"ua": self.ua_target, "ug1": self.ug1_target, "ug2": self.ug2_target}[output]

    def _deltas_out_of_place(self) -> List[str]:
        errors: List[str] = []
        ua, delta_ua = float(self.ua_target.value()), float(self.delta_ua.value())
        if ua - delta_ua < 0:
            errors.append(t("health.Plan_err_ua_delta"))
            self._mark(STYLE_INPUT_ERROR, self.ua_target, self.delta_ua)
        if delta_ua < UA_RESOLUTION_V:
            errors.append(t("health.Plan_err_delta_ua_small"))
            self._mark(STYLE_INPUT_ERROR, self.delta_ua)
        if float(self.delta_ug1.value()) < UG1_RESOLUTION_V:
            errors.append(t("health.Plan_err_delta_ug1_small"))
            self._mark(STYLE_INPUT_ERROR, self.delta_ug1)
        return errors

    def _voltages_beyond_the_tester(self, steps: Sequence[Dict]) -> List[str]:
        errors: List[str] = []
        for name, volts in beyond_the_tester(steps).items():
            low, high = SET_LIMITS[name]
            errors.append(t("health.Plan_err_beyond", name=name.capitalize(), value=f"{volts:g}",
                            low=f"{low:g}", high=f"{high:g}"))
            self._mark(STYLE_INPUT_ERROR, self._target_of(name))
        return errors

    def _steps_too_wide_for_the_tube(self, held: Sequence[HeldStep]) -> List[str]:
        """The steps that are taken narrower than the fields say."""
        fields = {"ua": self.delta_ua, "ug1": self.delta_ug1, "ug2": self.delta_ug2}
        for step in held:
            self._mark(STYLE_INPUT_WARN, fields[step.output])
        return [t("health.Plan_warn_step_held", name=t(f"common.{step.output.capitalize()}"),
                  asked=f"{step.asked_v:g}", taken=f"{step.taken_v:g}", what=step.kind.capitalize(),
                  power=f"{step.power_w:.1f}", limit=f"{step.limit_w:.1f}") for step in held]

    def _steps_not_around_the_point(self, lamp: Optional[LampConfig], steps: Sequence[Dict], an: int) -> List[str]:
        """Where a range has no room on both sides of the point, its steps are
        moved or drawn together; and so are those that are too much for the
        tube."""
        ua, ug1 = float(self.ua_target.value()), float(self.ug1_target.value())
        delta_ua, delta_ug1 = float(self.delta_ua.value()), float(self.delta_ug1.value())
        delta_ug2 = float(self.delta_ug2.value())
        warnings: List[str] = []
        if steps:
            taken = steps_of_a_plan(self.measurement_plan(lamp, an), lamp, self._ctx.get_app_config())
            warnings += self._steps_too_wide_for_the_tube(taken.held)
            delta_ua, delta_ug2 = taken.delta_ua, taken.delta_ug2
            low, high = min(taken.biases), max(taken.biases)
            if taken.s_from_below:
                warnings.append(t("health.Plan_warn_s_below", low=f"{low:.2f}", high=f"{ug1:.2f}"))
            elif step_of_s(min(ug1, 0.0), delta_ug1)[0] < delta_ug1 and "ug1" not in {one.output for one in taken.held}:
                warnings.append(t("health.Plan_warn_s_narrower", low=f"{low:.2f}", high=f"{high:.2f}"))

        has_a_screen = lamp is not None and not lamp.is_triode
        ua_max = DEFAULT_LIMITS["ua_max"]
        if lamp:
            ua_max = r_step_top(lamp, ua, float(self.ug2_offset.value()) if has_a_screen and self.is_tied else 0.0)
        center, method = compute_shifted_r_center(ua, delta_ua, ua_max)
        if method == CENTER_SHIFTED:
            warnings.append(t("health.Plan_warn_shifted_r", center=int(center),
                              low=int(center - delta_ua), high=int(center + delta_ua)))
            self._mark(STYLE_INPUT_WARN, self.ua_target, self.delta_ua)

        if has_a_screen and not self.is_tied:
            center, method = compute_shifted_sg2_center(
                float(self.ug2_target.value()), delta_ug2, DEFAULT_LIMITS["ug2_max"])
            if method == CENTER_SHIFTED:
                warnings.append(t("health.Plan_warn_shifted_sg2", center=int(center)))
                self._mark(STYLE_INPUT_WARN, self.ug2_target)
        return warnings

    def _not_as_the_reference(self, plan: Dict, lamp: LampConfig, reference: Dict) -> List[str]:
        """What a comparison with the reference will be worth."""
        warnings: List[str] = []
        if reference.get(REFERENCE_NO_VALUES_KEY):
            # nothing to compare the tube with in this connection:
            # the test runs, its percentages and index will not
            warnings.append(reference_no_values_line(
                lamp.tube_type, reference.get(REFERENCE_SCREEN_AWAY_KEY)))
        gap = reference_gap(plan, lamp, reference)
        if gap.off:
            # (against another connection the figures are compared as they are)
            key = ("health.Plan_warn_off_reference" if gap.connections
                   else "health.Plan_warn_carried" if index_can_be_carried(plan, lamp, reference)
                   else "health.Plan_warn_too_far")
            warnings.append(t(key, point=operating_point_text(gap.reference, lamp.is_triode)))
            self._mark(STYLE_INPUT_WARN, *map(self._target_of, gap.off))
        if gap.connections:
            # the reference was measured in another connection of
            # the tube: equal voltages do not make it the same point
            planned, measured_in = gap.connections
            warnings.append(t("health.Plan_warn_off_connection",
                              plan=connection_word(planned), ref=connection_word(measured_in)))
        held = off_hold_text(plan["op"][HOLD_S_KEY], held_for(reference.get("conditions")))
        if held:
            warnings.append(held)
            self._mark(STYLE_INPUT_WARN, self.hold_s)
        return warnings

    def _power_near_the_rating(self, plan: Dict, lamp: LampConfig, reference: Dict) -> List[str]:
        power = plan_anode_power(plan, lamp, reference)
        if power is None or power.pct < self._ctx.get_app_config().health_pa_plan_warn_pct:
            return []
        self._mark(STYLE_INPUT_WARN, self.ua_target)
        return [_power_of_the_plan(power)]

    def _say(self, style: str, messages: Sequence[str], heading: str = "") -> None:
        """What is to be said of the plan, the first thing
        first: the column has three rows to spare, and what does not fit is
        cut off at the bottom. The tooltip has it whole, with ``heading``
        before it."""
        self.validation_label.setStyleSheet(style)
        self.validation_label.setText("\n".join(messages))
        self.validation_label.setToolTip("\n".join([heading, *messages] if heading else messages))
