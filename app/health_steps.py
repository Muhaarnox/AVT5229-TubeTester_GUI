"""The steps of a Health test: what they are called - in the words of its plan,
live and in a record alike; a record keeps tags of the program ("srk_r3",
"emission_80" at whatever share of the heater), and the table showed them - and
the table itself."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

from PySide6.QtCore import Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QApplication, QGroupBox, QHBoxLayout, QHeaderView, QMessageBox, QPushButton, QTableWidget,
    QTableWidgetItem, QVBoxLayout,
)

from app.health_columns import STEPS_COLUMNS, StepsColumn, apply_header, steps_header_tooltips
from app.health_history import table_to_tsv
from app.ui_theme import (
    HEALTH_MIN_SECTION_SIZE,
    HEALTH_STEP_EMISSION_100,
    HEALTH_STEP_EMISSION_80,
    HEALTH_STEP_OP,
    HEALTH_STEP_SRK,
    HEALTH_STEPS_COL_WIDTHS,
    apply_tight,
)
from app.widget_factory import FormattedNumericItem
from i18n_setup import t
from lm19.constants import MW_PER_W, PERCENT
from lm19.health import (
    STEP_BIAS_SERVO, STEP_BIAS_SERVO_OP, STEP_BIAS_SERVO_RESTORE, heater_share_of,
)
from lm19.health_events import (
    STEP_EMISSION_100, STEP_EMISSION_80, STEP_OP, STEP_OP_END, STEP_R, STEP_S, STEP_SG2, STEP_SRK,
)
from lm19.health_planning import (
    BELOW, ABOVE, emission_step_name, r_step_name, s_step_names, sg2_step_name,
)
from lm19.label_formats import NO_VALUE

# ── module local constants ──
_SERVO_KEYS: Dict[str, str] = {
    STEP_BIAS_SERVO: "health.step_servo_probe",
    STEP_BIAS_SERVO_OP: "health.step_servo_op",
    STEP_BIAS_SERVO_RESTORE: "health.step_servo_restore",
}
# where a step of two stands about the operating point, by its turn
_SIDES = (BELOW, ABOVE)
# What sets the rows apart. The ACCEPTED servo point shares the OP colour: it
# is the measuring point of the run. Intermediate probes and the
# restore-to-plan row stay uncoloured — approach trajectory, not results.
_COLORS: Dict[str, QColor] = {
    STEP_OP: HEALTH_STEP_OP,
    STEP_OP_END: HEALTH_STEP_OP,
    STEP_BIAS_SERVO_OP: HEALTH_STEP_OP,
    STEP_EMISSION_100: HEALTH_STEP_EMISSION_100,
    STEP_EMISSION_80: HEALTH_STEP_EMISSION_80,
}
# before a step that has been measured
_DONE_MARK = "✓"


def _is_of_s(tag: str) -> bool:
    """(The tags of the screen begin as those of S do.)"""
    return tag.startswith(STEP_S) and not tag.startswith(STEP_SG2)


def _s_names(points: Sequence[Dict]) -> List[str]:
    """The names of the steps of S of a whole test: around the operating point,
    or below it alone where the grid had no room above."""
    steps = [point for point in points if _is_of_s(str(point.get("step", "")))]
    at = [point for point in points if point.get("step") in (STEP_OP, STEP_BIAS_SERVO_OP)]
    below_alone = bool(steps and at) and float(steps[-1].get("ug1") or 0.0) < float(at[-1].get("ug1") or 0.0)
    return s_step_names(len(steps), below_alone)


def step_names(points: Sequence[Dict]) -> List[str]:
    """What each of the points of a test is called."""
    of_s = iter(_s_names(points))
    of_r, of_sg2 = iter(_SIDES), iter(_SIDES)
    names: List[str] = []
    for point in points:
        tag = str(point.get("step", ""))
        if _is_of_s(tag):
            name = next(of_s, tag)
        elif tag.startswith(STEP_SG2):
            side = next(of_sg2, None)
            name = tag if side is None else sg2_step_name(side)
        elif tag.startswith(STEP_R):
            side = next(of_r, None)
            name = tag if side is None else r_step_name(side)
        else:
            name = lone_step_name(point, points)
        names.append(name)
    return names


def lone_step_name(point: Dict, points: Sequence[Dict]) -> str:
    """What a point is called by itself, whatever stands beside it: the
    operating point, the servo, a level of the heater. A tag of anything else
    stays visible as it is."""
    tag = str(point.get("step", ""))
    if tag == STEP_OP:
        return t("health.step_op")
    if tag == STEP_OP_END:
        return t("health.step_op_end")
    if tag in _SERVO_KEYS:
        return t(_SERVO_KEYS[tag])
    share: Optional[float] = 1.0 if tag == STEP_EMISSION_100 else (
        heater_share_of(point, list(points)) if tag == STEP_EMISSION_80 else None)
    return tag if share is None else emission_step_name(PERCENT * share)


# ── the rows of the table ──

def step_color(tag: str) -> Optional[QColor]:
    color = _COLORS.get(tag)
    return HEALTH_STEP_SRK if color is None and tag.startswith(STEP_SRK) else color


def _figure(value: object) -> Optional[float]:
    return float(value) if isinstance(value, (int, float)) else None


def _point_details(point: Dict) -> str:
    """Details text for a measured point, composed at the UI border
    from the STRUCTURED fields the point carries (ref_ia,
    bias_shift_v) — the saved JSON stays locale-independent, and the
    live and history views render identically."""
    step = str(point.get("step", ""))
    if step == STEP_BIAS_SERVO_RESTORE:
        return t("health.Detail_servo_restore")
    if step == STEP_BIAS_SERVO_OP:
        shift = point.get("bias_shift_v")
        if isinstance(shift, (int, float)):
            return t("health.Detail_servo_op", shift=f"{shift:+.2f}")
    if step.startswith(STEP_BIAS_SERVO):
        ref = point.get("ref_ia")
        ia = point.get("ia")
        if isinstance(ref, (int, float)) and isinstance(ia, (int, float)):
            return t("health.Detail_servo_probe",
                     ref=f"{ref:.1f}", delta=f"{ia - ref:+.1f}")
    return str(point.get("details", "") or "")


def _measured_row(point: Dict, name: str) -> List[object]:
    ua, ug1, ug2, uh, ih, ia, ig2 = (_figure(point.get(key)) for key in ("ua", "ug1", "ug2", "uh", "ih", "ia", "ig2"))
    pa = ua * ia / MW_PER_W if ua is not None and ia is not None else None
    pg2 = ug2 * ig2 / MW_PER_W if ug2 is not None and ig2 is not None else None
    return [name, ua, ug1, ug2, uh, ih, ia, ig2, pa, pg2, _point_details(point)]


def _planned_row(step: Dict) -> List[object]:
    """(What a step will draw nobody knows before it is taken.)"""
    return [step.get("step", ""), step.get("ua"), step.get("ug1"), step.get("ug2"), step.get("uh"), step.get("ih"),
            None, None, None, None, step.get("details", "")]


def _is_of_the_plan(point: Dict) -> bool:
    """Single source for the plan-cursor predicate: bias-servo rows
    (probes, the accepted OP, the restore) are trajectory points the
    plan never contained — they must not eat plan slots, or every
    probe would shift the preview by one row."""
    return not str(point.get("step", "")).startswith(STEP_BIAS_SERVO)


def _cell_text(column: int, value: float) -> str:
    if column in (StepsColumn.UA, StepsColumn.UG2):     # set and read to a volt
        return f"{value:.1f}".removesuffix(".0")
    if column in (StepsColumn.IH, StepsColumn.PA, StepsColumn.PG2):
        return f"{value:.3f}"
    return f"{value:.2f}"


class StepsBox(QGroupBox):
    """The steps in a table: those of the plan; those a test under way has
    measured, over what is left of its plan; or those of a stored test. The
    table is a view: every point of the test under way is kept here, whatever
    the table shows meanwhile."""

    # from a stored test back to the one that goes on
    back_to_the_test = Signal()

    def __init__(self, test_goes_on: Callable[[], bool]) -> None:
        super().__init__(t("health.Steps"))
        self._test_goes_on = test_goes_on
        self.points: List[Dict] = []        # ... of the test under way, or of the last
        self.planned: List[Dict] = []
        self._servo_shift_v = 0.0           # how far the servo has moved the grid from the plan
        self.shows_the_test = True          # ... and not a stored one

        layout = QVBoxLayout(self)
        apply_tight(layout)
        actions = QHBoxLayout()
        self.copy_btn = QPushButton(t("health.Copy_points"))
        self.copy_btn.setToolTip(t("tip.Health_copy_points"))
        self.copy_btn.clicked.connect(self._copy)
        actions.addWidget(self.copy_btn)
        # Return-to-live: visible only while a test runs AND the table
        # shows a stored measurement the user clicked in the history.
        self.live_btn = QPushButton(t("health.Steps_live_btn"))
        self.live_btn.setToolTip(t("tip.Health_steps_live_btn"))
        self.live_btn.setVisible(False)
        self.live_btn.clicked.connect(self.back_to_the_test)
        actions.addWidget(self.live_btn)
        actions.addStretch(1)
        layout.addLayout(actions)
        self.table = QTableWidget(0, len(STEPS_COLUMNS))
        apply_header(self.table, STEPS_COLUMNS, steps_header_tooltips())
        self.table.setToolTip(t("tip.Health_steps_table"))
        self.table.setSortingEnabled(False)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        header = self.table.horizontalHeader()
        header.setMinimumSectionSize(HEALTH_MIN_SECTION_SIZE)
        for column, width in enumerate(HEALTH_STEPS_COL_WIDTHS):
            self.table.setColumnWidth(column, width)
        # (the names of the steps are words of the language, some of them long)
        header.setSectionResizeMode(StepsColumn.STEP, QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)
        layout.addWidget(self.table)

    # ── a test under way ──

    def begin(self) -> None:
        """A test starts: the table goes back to the live view, whatever the
        user was reading before."""
        self.points = []
        self._servo_shift_v = 0.0
        self.shows_the_test = True
        self.live_btn.setVisible(False)

    def leave(self) -> None:
        """No test goes on: there is nothing to go back to."""
        self.live_btn.setVisible(False)

    def add(self, point: Dict) -> None:
        """In history mode the point only lands in the buffer — the user is
        reading a stored measurement, the table must not jump."""
        self.points.append(dict(point))
        if self.shows_the_test:
            self.show_the_test()

    def accept_the_servo(self, shift_v: Optional[float]) -> None:
        """The accepted probe already sits in the buffer under a plain
        probe tag (its live_point predates the acceptance): retag
        the last servo row and attach the shift so the live view
        shows the OP row without waiting for the final re-render. The steps
        still to come are taken around the bias accepted."""
        for point in reversed(self.points):
            if not _is_of_the_plan(point):
                point["step"] = STEP_BIAS_SERVO_OP
                point["bias_shift_v"] = shift_v
                break
        self._servo_shift_v = shift_v or 0.0
        if self.shows_the_test:
            self.show_the_test()

    def show_the_test(self) -> None:
        """Hybrid live view: measured points on top — under their OWN
        names (a servo probe is a row of the servo, never a mislabelled
        plan row) — and the not-yet-reached tail of the plan below. (Adaptive
        emission-descent points beyond the grid merely exhaust the tail
        early, which is harmless for a preview.)"""
        self.shows_the_test = True
        self.live_btn.setVisible(False)
        taken = sum(map(_is_of_the_plan, self.points))
        tail = self.planned[taken:]
        self.table.setRowCount(len(self.points) + len(tail))
        # every point of the plan has the localized name and the Details of its
        # planned row; servo probes (and descent points past the plan) are
        # named by themselves
        planned = iter(self.planned)
        for row, point in enumerate(self.points):
            cells = _measured_row(point, lone_step_name(point, self.points))
            of_the_plan = next(planned, None) if _is_of_the_plan(point) else None
            # (without a heater to lower the test ends with its point once more, in the place of the emission)
            if of_the_plan is not None and str(point.get("step", "")).startswith(of_the_plan.get("of", "")):
                cells[StepsColumn.STEP] = of_the_plan.get("step", cells[StepsColumn.STEP])
                cells[StepsColumn.DETAILS] = cells[StepsColumn.DETAILS] or of_the_plan.get("details", "")
            cells[StepsColumn.STEP] = f"{_DONE_MARK} {cells[StepsColumn.STEP]}"
            self._fill(row, cells, step_color(str(point.get("step", ""))))
        for row, step in enumerate(tail, len(self.points)):
            around = {**step, "ug1": step["ug1"] + self._servo_shift_v} if "ug1" in step else step
            self._fill(row, _planned_row(around), step_color(step.get("of", "")))
        if self.points:
            self.table.scrollToItem(self.table.item(len(self.points) - 1, 0))

    # ── a plan, or a stored test ──

    def show_the_plan(self, steps: Sequence[Dict]) -> None:
        self.planned = list(steps)
        self.table.setRowCount(len(steps))
        for row, step in enumerate(steps):
            self._fill(row, _planned_row(step), step_color(step.get("of", "")))

    def show_none(self) -> None:
        self.table.setRowCount(0)

    def show_a_record(self, points: Sequence[Dict]) -> None:
        """The steps of a test that is over. While another goes on its points
        keep landing in the buffer, and the button is the way back to it."""
        self.shows_the_test = False
        self.live_btn.setVisible(self._test_goes_on())
        self.table.setRowCount(len(points))
        for row, (point, name) in enumerate(zip(points, step_names(points))):
            self._fill(row, _measured_row(point, name), step_color(str(point.get("step", ""))))

    def _fill(self, row: int, cells: Sequence[object], color: Optional[QColor]) -> None:
        for column, value in enumerate(cells):
            # (a plain item shows a number its own way: with the point of the
            # system, and as many decimals as it has)
            item = (FormattedNumericItem(float(value), _cell_text(column, value)) if isinstance(value, (int, float))
                    else QTableWidgetItem(str(value) if value not in (None, "") else NO_VALUE))
            if isinstance(value, str):
                item.setToolTip(value)          # (the last column cuts a long one)
            if color is not None:
                item.setBackground(color)
            self.table.setItem(row, column, item)

    def _copy(self) -> None:
        lines, count = table_to_tsv(self.table, selected_only=True)
        if not count:
            lines, count = table_to_tsv(self.table, selected_only=False)
        if not count:
            return
        QApplication.clipboard().setText("\n".join(lines))
        QMessageBox.information(self, t("msg.Save"), t("health.Points_copied", count=count))
