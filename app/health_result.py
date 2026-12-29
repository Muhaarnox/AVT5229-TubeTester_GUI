"""The result of a Health test: the panel beside its plan, and in words what
its figures have to be read with."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple

from PySide6.QtWidgets import QApplication, QGridLayout, QLabel, QPushButton

from app.health_columns import (
    emission_verdict_text,
    held_words,
    health_index_tooltip,
    health_verdict_text,
    health_verdict_tooltip,
    reserve_judged,
    reserve_tooltip,
)
from app.health_history import (
    AT_THE_CEILING_MARK,
    COL_INDEX,
    COL_PERCENTS,
    about_columns,
    brought_current_text,
    cathode_current_text,
    cell_notes,
    cold_heater_text,
    drift_text,
    emission_doubts,
    hold_cut_text,
    hold_drift_text,
    how_the_current_went,
    index_may_be_compared,
    no_reference_values_text,
    off_connection_text,
    off_reference_text,
    over_pa_max_text,
    previous_test,
    recorded_hold_text,
    srk_of_another_current_text,
)
from app.ui_theme import apply_tight
from app.widget_factory import TitleRowButtonGroupBox
from i18n_setup import t
from lm19.config import LampConfig, find_lamp
from lm19.constants import PERCENT
from lm19.health import (
    BIAS_SERVO_DISABLED,
    BIAS_SERVO_NO_REFERENCE,
    BIAS_SERVO_OK,
    BIAS_SERVO_UNREACHABLE,
    HEALTH_VERDICT_NA,
    at_the_ceiling,
    recorded_reserve,
    reserve_is_an_estimate,
)
from lm19.health_hold import held_alike, held_for
from lm19.health_records import cathode_verdict_of, verdict_of
from lm19.label_formats import ESTIMATE_MARK, NO_VALUE, format_label, warned, when_text

if TYPE_CHECKING:
    from app.app_context import AppContext

log = logging.getLogger(__name__)

# Bias-servo status -> i18n key: a bijection with lm19.health.BIAS_SERVO_STATUSES.
BIAS_SERVO_STATUS_KEYS = {
    BIAS_SERVO_OK: "health.Bias_servo_ok",
    BIAS_SERVO_DISABLED: "health.Bias_servo_disabled",
    BIAS_SERVO_NO_REFERENCE: "health.Bias_servo_no_reference",
    BIAS_SERVO_UNREACHABLE: "health.Bias_servo_unreachable",
}


def bias_servo_status_text(code: object) -> str:
    """Translate a bias-servo status; unknown codes degrade to 'disabled'."""
    key = BIAS_SERVO_STATUS_KEYS.get(str(code))
    if key is None:
        log.warning("Unknown bias servo status: %r", code)
        return t(BIAS_SERVO_STATUS_KEYS[BIAS_SERVO_DISABLED])
    return t(key)


def _is_figure(value: object) -> bool:
    return isinstance(value, (int, float))


def _number(value: Optional[float], digits: int) -> str:
    return f"{value:.{digits}f}" if _is_figure(value) else NO_VALUE


def _percentage(label: str, value: Optional[float], about: bool = False) -> str:
    """*about* - it was worked out at another point than the tube was read at."""
    if not _is_figure(value):
        return f"{label}: {NO_VALUE}"
    # a percentage on the ceiling scores are limited to: that or more
    mark = AT_THE_CEILING_MARK if at_the_ceiling(float(value)) else ESTIMATE_MARK if about else ""
    return f"{label}: {mark}{format_label('pct', value)}"


def _with_its_error(value: Optional[float], share: Optional[float]) -> str:
    """A figure and how far it may be off, a *share* of it."""
    if not _is_figure(value):
        return NO_VALUE
    if _is_figure(share):
        return format_label("err_abs", value, error=abs(value * share))
    return format_label("err_plain", value)


class ResultBox(TitleRowButtonGroupBox):
    """The result of one test: of the last that ran, or of the one whose row
    of the history is chosen. It stands beside the plan of the tube selected:
    the result is shown while that is the tube tested, and comes back with
    it."""

    def __init__(self, ctx: AppContext, get_history: Callable[[], List[Dict]]) -> None:
        """*get_history* - the tests of the tube selected: how the index has
        moved is told against the one before."""
        # Copy lives in the title row next to the box name: the header
        # space is otherwise empty, so the grid does not spend a row on
        # the button.
        copy_btn = QPushButton(t("health.Copy_result"))
        super().__init__(t("health.Result"), copy_btn)
        self._ctx = ctx
        self._get_history = get_history
        # the test shown, and shown again with its tube
        self.measurement: Optional[Dict] = None
        self._note_of_the_index = ""
        self.copy_btn = copy_btn
        self.copy_btn.setToolTip(t("tip.Health_copy_result"))
        self.copy_btn.clicked.connect(self._copy)
        self._build()

    def _build(self) -> None:
        self.index = QLabel(t("health.Index_none"))
        self.verdict = QLabel(t("health.Verdict_none"))
        self.delta = QLabel(t("health.Delta_none"))
        self.pct = QLabel(t("health.Result_pct_none"))
        self.ia_abs = QLabel(t("health.Result_ia_none"))
        self.srk = QLabel(t("health.Result_srk_none"))
        self.sg2 = QLabel(t("health.Result_sg2_none"))
        self.bias = QLabel("")
        self.bias.setToolTip(t("tip.Health_result_bias"))
        self.bias.setVisible(False)
        # A run taken off the operating point of its reference says so
        # on a row of its own: a long line under the verdict would set
        # the width of the whole panel.
        self.off_point = QLabel("")
        self.off_point.setWordWrap(True)
        self.off_point.setVisible(False)
        # what is said of the emission is a sentence at times: on a line of its
        # own it wraps, and in a cell it set the width of the whole panel
        self.emission = QLabel(t("health.Emission_none"))
        self.emission.setWordWrap(True)

        # Index and verdict are explained from the configured weights and
        # thresholds — the same text the Index column header carries.
        cfg = self._ctx.get_app_config()
        self.index.setToolTip(health_index_tooltip(cfg, self._ctx.get_lamps() or []))
        self.verdict.setToolTip(health_verdict_tooltip(cfg))
        self.delta.setToolTip(t("tip.Health_result_delta"))
        self.pct.setToolTip(t("tip.Health_result_pct"))
        self.ia_abs.setToolTip(t("tip.Health_result_ia"))
        self.srk.setToolTip(t("tip.Health_result_srk"))
        self.sg2.setToolTip(t("tip.Health_result_sg2"))
        self.emission.setToolTip(t("tip.Health_result_emission"))

        grid = QGridLayout(self)
        apply_tight(grid)
        grid.addWidget(self.index, 0, 0)
        grid.addWidget(self.verdict, 0, 1)
        grid.addWidget(self.delta, 0, 2)
        grid.addWidget(self.off_point, 1, 0, 1, 3)
        grid.addWidget(self.pct, 2, 0, 1, 3)
        grid.addWidget(self.ia_abs, 3, 0)
        grid.addWidget(self.srk, 3, 1, 1, 2)
        # Servo details live on their own row — inside the Ia cell they
        # visually merge with the S/R/K column. Hidden for plan-bias
        # runs, so it costs no height then.
        grid.addWidget(self.bias, 4, 0, 1, 3)
        grid.addWidget(self.sg2, 5, 0)
        grid.addWidget(self.emission, 5, 1, 1, 2)

    # ── which test it shows ──

    def is_of(self, tube_type: str) -> bool:
        """Whether the test is of a tube of this type."""
        return (self.measurement is not None
                and self.measurement.get("tube_type") == tube_type)

    def show_beside(self, tube_type: str) -> None:
        """The plan beside it is of this tube now."""
        if self.is_of(tube_type):
            self.show_test(self.measurement)
        else:
            self._show_nothing()

    def forget(self) -> None:
        """Back to "no result", and none kept to be saved as a type
        reference."""
        self.measurement = None
        self._show_nothing()

    def _show_nothing(self) -> None:
        self.setTitle(t("health.Result"))
        self._note_of_the_index = ""
        self.index.setText(t("health.Index_none"))
        self.verdict.setText(t("health.Verdict_none"))
        self.delta.setText(t("health.Delta_none"))
        self.delta.setToolTip(t("tip.Health_result_delta"))
        self.pct.setText(t("health.Result_pct_none"))
        self.ia_abs.setText(t("health.Result_ia_none"))
        self.srk.setText(t("health.Result_srk_none"))
        self.sg2.setText(t("health.Result_sg2_none"))
        self.bias.setText("")
        self.bias.setVisible(False)
        self.off_point.setText("")
        self.off_point.setVisible(False)
        self.emission.setText(t("health.Emission_none"))
        self.emission.setToolTip(t("tip.Health_result_emission"))

    # ── what it says of it ──

    def show_test(self, measurement: Dict) -> None:
        lamp = find_lamp(self._ctx.get_lamps() or [], str(measurement.get("tube_type") or ""))
        # what a figure has to be read with is told as in the history: by a
        # mark beside it and its tooltip
        told = cell_notes(measurement, lamp, self._ctx.get_app_config())
        self.setTitle(t("health.Result_of", lamp=measurement.get("lamp_id") or NO_VALUE,
                        when=when_text(str(measurement.get("timestamp") or "")) or NO_VALUE))
        self._show_the_index(measurement, told)
        self._show_what_to_read_it_with(measurement, lamp)
        self._show_the_change(measurement)
        self._show_the_percentages(measurement, told)
        self._show_the_current(measurement)
        self._show_the_emission(measurement)
        self._show_the_slopes(measurement)

    def _show_the_index(self, measurement: Dict, told: Dict[int, Tuple[str, str]]) -> None:
        health = measurement.get("health", {})
        index, about = health.get("index"), ESTIMATE_MARK if COL_INDEX in about_columns(measurement) else ""
        text = t("health.Index_line", index=f"{about}{index:.0f}") if _is_figure(index) else t("health.Index_none")
        mark, self._note_of_the_index = told.get(COL_INDEX, ("", ""))
        self.index.setText(f"{text} {mark.strip()}" if COL_INDEX in told else text)
        self.index.setToolTip("\n\n".join(filter(None, (
            self._note_of_the_index, health_index_tooltip(self._ctx.get_app_config(), self._ctx.get_lamps() or [])))))
        self.verdict.setText(t(
            "health.Result_verdict_line",
            verdict=health_verdict_text(verdict_of(measurement, self._ctx.get_app_config()) or HEALTH_VERDICT_NA)))

    def _show_what_to_read_it_with(self, measurement: Dict, lamp: Optional[LampConfig]) -> None:
        """Under the verdict: a tube that was over its anode rating, a hold cut
        short, the point the run was compared at. (The first of them is what the
        tube has paid for: there is room for two lines, and the rest is in the
        tooltip.)"""
        cfg = self._ctx.get_app_config()
        unsettled, woke = drift_text(measurement, cfg), hold_drift_text(measurement, cfg)
        cut, held = hold_cut_text(measurement), recorded_hold_text(measurement)
        notes = [note for note in (over_pa_max_text(measurement, lamp),
                                   warned(cut) if cut else "",
                                   cold_heater_text(measurement),
                                   warned(unsettled) if unsettled else "",
                                   warned(woke) if woke else "",
                                   no_reference_values_text(measurement),
                                   off_reference_text(measurement, lamp),
                                   off_connection_text(measurement),
                                   warned(held) if held else "",
                                   srk_of_another_current_text(measurement),
                                   cathode_current_text(measurement)) if note]
        self.off_point.setText("\n".join(notes))
        self.off_point.setToolTip("\n\n".join(notes))
        self.off_point.setVisible(bool(notes))

    def _show_the_change(self, measurement: Dict) -> None:
        """How the index has moved since the last test of the lamp that it may
        be set beside, and in the tooltip which one that was."""
        lamps, cfg = self._ctx.get_lamps() or [], self._ctx.get_app_config()
        before = previous_test(measurement, self._get_history(),
                               lambda entry: index_may_be_compared(entry, lamps, cfg))
        if before is None:
            self.delta.setText(t("health.Delta_none"))
            told = t("health.Delta_no_previous")
        else:
            was = before["health"]["index"]
            # (of the two as they are shown: 89 after 88 was "+0")
            self.delta.setText(t(
                "health.Delta_line", delta=f"{round(measurement['health']['index']) - round(was):+d}"))
            told = t("health.Delta_since", index=f"{was:.0f}", when=when_text(str(before.get("timestamp") or "")))
            held_then = held_for(before.get("conditions"))
            if held_then is not None and not held_alike(held_then, held_for(measurement.get("conditions"))):
                told += "\n" + t("health.Delta_since_held", held=held_words(held_then))
        self.delta.setToolTip("\n".join((t("tip.Health_result_delta"), told)))

    def _show_the_percentages(self, measurement: Dict, told: Dict[int, Tuple[str, str]]) -> None:
        metrics, about = measurement.get("health", {}).get("metrics", {}), about_columns(measurement)
        ia, s, r, k = COL_PERCENTS
        self.pct.setText("  ".join((
            _percentage(t("health.Pct_Ia"), metrics.get("ia_pct"), ia in about),
            _percentage(t("health.Pct_S"), metrics.get("s_pct"), s in about),
            _percentage(t("health.Pct_R"), metrics.get("r_pct"), r in about),
            _percentage(t("health.Pct_K"), metrics.get("k_pct"), k in about))))
        # the percentages are of the current at the bias of the reference, and
        # the current shown beside them is the one that was read
        brought = brought_current_text(measurement)
        of_the_card = "\n".join(told[column][1] for column in sorted(COL_PERCENTS) if column in told)
        for label, tip, more in ((self.pct, "tip.Health_result_pct", of_the_card),
                                 (self.ia_abs, "tip.Health_result_ia", how_the_current_went(measurement)),
                                 (self.bias, "tip.Health_result_bias", "")):
            label.setToolTip("\n".join(filter(None, (t(tip), brought, more))))

    def _show_the_current(self, measurement: Dict) -> None:
        """The current, and on a row of its own what the bias servo did:
        merged into the cell of the current it runs into the S/R/K column."""
        health = measurement.get("health", {})
        ia_op = health.get("raw", {}).get("ia_op")
        self.ia_abs.setText(format_label("ia", ia_op) if _is_figure(ia_op) else t("health.Result_ia_none"))
        text = self._what_the_servo_did(health.get("bias_servo") or {}, health.get("metrics", {}),
                                        elsewhere=COL_INDEX in about_columns(measurement))
        self.bias.setText(text)
        self.bias.setVisible(bool(text))

    @staticmethod
    def _what_the_servo_did(servo: Dict, metrics: Dict, elsewhere: bool = False) -> str:
        """*elsewhere* - the plan stood at another point than the reference, and
        the share is of the current worked out there."""
        status = servo.get("status", BIAS_SERVO_DISABLED)
        if status == BIAS_SERVO_DISABLED:
            return ""
        if status != BIAS_SERVO_OK:
            return t("health.Result_bias_failed", status=bias_servo_status_text(status)).strip()
        # S was measured at the reference current — say at which bias,
        # because the bias shift is itself the diagnostic.
        text = t("health.Result_bias_line", ug1=_number(servo.get("ug1"), 2),
                 shift=_number(metrics.get("bias_shift_v"), 2)).strip()
        plan_pct = metrics.get("ia_plan_pct")
        if _is_figure(plan_pct):
            # The wear figure ia_pct no longer carries (it reads
            # ~100 at the reference current by construction).
            mark = AT_THE_CEILING_MARK if at_the_ceiling(plan_pct) else ESTIMATE_MARK if elsewhere else ""
            text += t("health.Result_bias_carried" if elsewhere else "health.Result_bias_plan",
                      pct=mark + _number(plan_pct, 0))
        return text

    def _show_the_emission(self, measurement: Dict) -> None:
        health = measurement.get("health", {})
        metrics = health.get("metrics", {})
        ratio = metrics.get("emission_ratio")
        # (as the row of the test in the history says it: found in its sweep
        # anew. The one of its day stood here beside it: "0 %" in the row of a
        # spent tube and "over 50 %, a sound cathode" in this line)
        reserve, at_least = recorded_reserve(measurement)
        self.emission.setToolTip(t("tip.Health_result_emission"))
        if not _is_figure(ratio):
            self.emission.setText(t("health.Emission_none"))
            return
        text = t("health.Result_em_line", emission=f"{t('health.col_Emission')}: {ratio:.3f}",
                 verdict=emission_verdict_text(cathode_verdict_of(measurement, self._ctx.get_app_config())))
        if _is_figure(reserve):
            text += t("health.Result_em_reserve_min" if at_least else "health.Result_em_reserve",
                      pct=_number(reserve, 0), verdict=reserve_judged(reserve))
            # A knee estimated from a single falling point (or a
            # clamped/degenerate fit) is a bracket, not a fit —
            # the number must not read as solid.
            if reserve_is_an_estimate(measurement):
                text += t("health.Result_em_knee_lowconf")
            # Interpretation bands on hover — "reserve 15%" alone
            # does not say whether that is good or bad.
            self.emission.setToolTip(reserve_tooltip(self._ctx.get_app_config()))
        # A ratio measured far below the tube's current capability
        # cannot see a depleted cathode — qualify it rather than let
        # "reserve normal" stand unconditionally.
        if metrics.get("emission_low_sensitivity"):
            text += t("health.Result_em_low_sens",
                      pct=_number((metrics.get("emission_sensitivity_ratio") or 0.0) * PERCENT, 0))
        text += "".join("  " + doubt for doubt in emission_doubts(measurement))
        self.emission.setText(text)
        # (with a doubt or two it is longer than its place)
        self.emission.setToolTip(f"{text}\n\n{self.emission.toolTip()}")

    def _show_the_slopes(self, measurement: Dict) -> None:
        srk = measurement.get("srk", {})
        shares = srk.get("uncertainty") or {}
        s, r, k, sg2 = (_with_its_error(srk.get(name), shares.get(f"{name}_rel")) for name in ("s", "r", "k", "sg2"))
        self.srk.setText(t("health.Result_srk_line", s=s, r=r, k=k))
        gain = srk.get("mu_g1g2")
        self.sg2.setText(
            t("health.Result_sg2_line", sg2=sg2, mu=format_label("mu", gain) if _is_figure(gain) else NO_VALUE)
            if srk.get("sg2") is not None else t("health.Result_sg2_none"))

    def _copy(self) -> None:
        lines = [
            self.title(),
            self.index.text(),
            self._note_of_the_index,
            self.verdict.text(),
            self.delta.text(),
            self.off_point.text(),
            self.pct.text(),
            self.ia_abs.text(),
            self.bias.text(),
            self.srk.text(),
            self.sg2.text(),
            self.emission.text(),
        ]
        QApplication.clipboard().setText("\n".join(line for line in lines if line))
