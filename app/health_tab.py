"""The Tube Health tab: a tube is tested by a plan, its result is judged against
a reference and kept, and the lamps of a history are matched.

The tab holds which lamp all of it is of and what passes between its parts; each
of those owns its widgets and its state: the plan (``health_plan``), what the
tube is compared with (``health_references``), the test under way
(``health_run``), its steps (``health_steps``), its result (``health_result``),
the history (``health_history_table``) and the match made of it
(``health_matching``)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, Dict, Optional, Sequence, Tuple

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QMessageBox, QPushButton, QSplitter, QTabWidget, QVBoxLayout, QWidget

from app.card_questions import may_run_by_its_card
from app.health_history_table import HealthHistory, record_of
from app.health_matching import HealthMatching
from app.health_plan import PlanBox
from app.health_record_name import RecordName, default_record_name
from app.health_references import ReferenceBox
from app.health_result import ResultBox
from app.health_run import AskedTest, RunControls
from app.health_steps import StepsBox
from app.hw_ownership import may_command, port_is_open
from app.lamp_panel import LampPanel
from app.live_panel import LIVE_COMPACT, LivePanel
from app.save_recovery import save_with_recovery, suggested_filename
from app.ui_theme import (
    HEALTH_COLUMN_SPACING, HEALTH_SPLITTER_SIZES, HEALTH_TABLES_SPLITTER_SIZES, MARGIN, SPACING_NORMAL,
    apply_no_margin,
)
from app.widget_factory import FilledFields
from i18n_setup import t
from lm19.config import LampConfig, find_lamp
from lm19.constants import PERCENT
from lm19.health_measurements import save_health_measurement
from lm19.measurements import get_section

if TYPE_CHECKING:
    from app.app_context import AppContext
    from app.workers import HealthWorker
    from lm19.protocol import LM19Serial
    from lm19.safe_reset import ResetOutcome

log = logging.getLogger(__name__)

# ── module local constants ──
# An ID of a lamp that is being typed is taken so long after its last letter.
_ID_TAKEN_AFTER_MS = 350


class HealthTab(QWidget):
    def __init__(self, ctx: AppContext, *, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.on_load_to_manual: Optional[Callable[[Dict, str], None]] = None
        # what the user has let a test go by (``_may_test_this_tube``)
        self._agreed_to: Optional[Tuple[str, str, float, int]] = None
        # the record of the last scan; None: none has been made
        self._scan: Optional[Dict] = None
        # the card the plan is filled from, and what it has filled
        self._card_of_the_plan: Optional[LampConfig] = None
        self._filled_by_the_card = FilledFields(self)
        self._make_the_parts()
        self._lay_out()
        self._connect_signals()
        self.refresh_lamps()

    def _make_the_parts(self) -> None:
        self.lamp_panel = LampPanel(name_label=t("health.Name"), show_name=True)
        self.tube_combo = self.lamp_panel.tube_combo
        self.lamp_id_edit = self.lamp_panel.lamp_id_edit
        self.name_edit = self.lamp_panel.name_edit
        self.anode_group = self.lamp_panel.anode_group
        self.from_scan_btn = QPushButton(t("health.From_scan"))
        self.from_scan_btn.setToolTip(t("tip.Health_from_scan"))
        self.from_scan_btn.setEnabled(False)
        self.lamp_panel.put_beside_the_section(self.from_scan_btn)
        self._record_name = RecordName(self.name_edit)
        self.live_panel = LivePanel(title=t("health.Live"), sep=": ", layout_mode=LIVE_COMPACT)
        self.plan = PlanBox(self.ctx)
        self.steps = StepsBox(lambda: self.run.goes_on)
        self.run = RunControls(self.ctx, self.live_panel, self.steps,
                               tests_emission=self.plan.emission_enabled.isChecked)
        self.references = ReferenceBox(self.lamp_panel, self.plan, self._lamp,
                                       options=(self.plan.emission_enabled, self.run.auto_preheat_cb))
        for button in (self.references.save_btn, self.references.set_active_btn):
            self.run.buttons.addWidget(button)
        self.run.buttons.addStretch(1)
        self.history = HealthHistory(self.ctx, self.lamp_panel.tube_type)
        self.table = self.history.table
        self.result = ResultBox(self.ctx, lambda: self.history.entries)
        self.matching = HealthMatching(self.ctx, self.history, self.lamp_panel.tube_type)
        self.match_panel = self.matching.panel
        self.history.of_one_test = (
            ("health.ctx_Repeat_test", self._load_plan_from_measurement),
            ("health.ctx_Load_to_manual", self._send_to_manual),
            ("health.ctx_Make_baseline", self.references.make_it_the_baseline),
            ("health.ctx_Find_similar", self.matching.find_similar),
            ("health.ctx_Find_similar_meas",
             lambda entry: self.matching.find_similar(entry, this_measurement=True)),
        )

    def _lay_out(self) -> None:
        measure = QWidget()
        measure_layout = QVBoxLayout(measure)
        apply_no_margin(measure_layout)
        measure_layout.setSpacing(HEALTH_COLUMN_SPACING)
        for part in (self.lamp_panel, self.references, self.plan, self.live_panel, self.run.box):
            measure_layout.addWidget(part)
        measure_layout.addLayout(self.run.status)
        measure_layout.addWidget(self.result)
        measure_layout.addStretch(1)
        self._left_tabs = QTabWidget()
        self._left_tabs.addTab(measure, t("health.match_tab_Measure"))
        self._left_tabs.addTab(self.match_panel, t("health.match_tab_Match"))

        tables = QSplitter(Qt.Orientation.Vertical)
        tables.addWidget(self.table)
        tables.addWidget(self.steps)
        tables.setSizes(HEALTH_TABLES_SPLITTER_SIZES)
        tables.setChildrenCollapsible(False)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        left, right = QWidget(), QWidget()
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes(HEALTH_SPLITTER_SIZES)
        left_layout = QVBoxLayout(left)
        apply_no_margin(left_layout)
        left_layout.addWidget(self._left_tabs)
        right_layout = QVBoxLayout(right)
        apply_no_margin(right_layout)
        right_layout.addLayout(self.history.filters)
        right_layout.addWidget(tables, 1)
        root = QVBoxLayout(self)
        root.setContentsMargins(MARGIN, MARGIN, MARGIN, MARGIN)
        root.setSpacing(SPACING_NORMAL)
        root.addWidget(splitter, 1)
        # Parts that are no widgets go with the tab, and their timers with
        # them - and after its widgets, which speak to them to the last: a
        # list that is taken down says that nothing is chosen in it.
        for part in (self.run, self.history, self.matching):
            part.setParent(self)

    def _connect_signals(self) -> None:
        self.lamp_panel.tube_changed.connect(self._on_tube_changed)
        self._id_typed = QTimer(self)
        self._id_typed.setSingleShot(True)
        self._id_typed.timeout.connect(self._on_lamp_id_changed)
        self.lamp_panel.lamp_id_changed.connect(self._on_lamp_id_edited)
        self.lamp_panel.anode_changed.connect(self._look_at_the_baseline_again)
        self.from_scan_btn.clicked.connect(self._take_the_lamp_of_the_scan)
        self.plan.changed.connect(self._on_plan_changed)
        self.plan.reset_btn.clicked.connect(self._reset_plan_defaults)
        self.plan.filled.connect(self._filled_by_the_card.note_of)
        # with the servo the test runs at the current of the reference:
        # what the plan warns of at its fixed bias no longer holds
        self.plan.bias_servo.toggled.connect(lambda *_: self._validate_plan())
        self.references.changed.connect(self._validate_plan)
        self.references.mode_combo.currentIndexChanged.connect(self._refresh_planned_info)
        self.references.baseline_changed.connect(self._look_at_the_baseline_again)
        self.references.save_btn.clicked.connect(self._save_as_type_ref)
        self.run.quick_btn.clicked.connect(lambda: self._start_test())
        self.run.warmed.connect(lambda: self._start_test(preheated=True))
        self.run.over.connect(self._validate_plan)
        self.run.finished.connect(self._on_test_finished)
        self.steps.back_to_the_test.connect(self._back_to_the_process)
        self.history.chosen.connect(self._on_record_chosen)
        self.history.deleted.connect(self.references.on_tests_deleted)
        self.history.deleted.connect(self._on_tests_deleted)
        self.matching.called.connect(lambda: self._left_tabs.setCurrentWidget(self.match_panel))

    # ── what the window tells the tab ──

    def refresh_lamps(self) -> str:
        """Take the cards of the tubes: at the start, when the tab opens with
        the tube of the Measure tab, and read anew. Then the tube stays, and
        of its plan all but what its card has changed and the user has not.
        Returned is a tube chosen here that has no card any more, or ""."""
        lamps = self.ctx.get_lamps() or []
        was = self.tube_combo.currentText()
        gone = self.lamp_panel.set_lamps(lamps, was or self.ctx.get_current_tube_type() or "")
        self._offer_the_lamp_of_the_scan()
        now = self.tube_combo.currentText()
        if was:
            if now != was:
                self._on_tube_changed(now)
            elif find_lamp(lamps, now) != self._card_of_the_plan:
                self._filled_by_the_card.anew(lambda: self._on_tube_changed(now))
            return gone
        if self.ctx.get_current_lamp_id():
            self.lamp_id_edit.setText(self.ctx.get_current_lamp_id())
        self._on_tube_changed(now)
        try:
            self.match_panel.load_from_config(self.ctx.get_app_config())
        except (KeyError, ValueError, OSError) as exc:
            # Best-effort load: missing keys / corrupt JSON / file-system
            # issues should not block the Health tab from opening.
            # Programming errors (AttributeError, TypeError) propagate.
            log.warning("The settings of the matching were not read: %s", exc)
        return gone

    def update_live_params(self, data: Dict) -> None:
        self._judge_the_readings()
        try:
            self.live_panel.update_values(data, self.ctx.get_calibration())
        except (KeyError, ValueError, TypeError) as exc:
            # Data errors from a transient comm tick: missing dict key,
            # malformed protocol value, decode of None. Programming
            # errors (AttributeError on a removed widget, NameError)
            # propagate so refactor regressions surface immediately.
            log.debug("health live param update failed: %s: %s",
                      type(exc).__name__, exc)

    def set_write_controls_locked(self, locked: bool) -> None:
        """The button here that commands the tester, for an emergency stop and
        for a port opened or closed. (Unlocked, the plan has its say.)"""
        self.run.quick_btn.setEnabled(not locked)
        if not locked:
            self._validate_plan()

    # what it does with a test, or tells it

    @property
    def worker(self) -> Optional[HealthWorker]:
        return self.run.worker

    @property
    def drives_the_tester(self) -> bool:
        return self.run.drives_the_tester

    @property
    def waits_for_its_preheat(self) -> bool:
        return self.run.waits_for_its_preheat

    def _stop_keep_heater(self) -> None:
        self.run.stop_keep_heater()

    def _stop_and_heater_off(self) -> None:
        self.run.stop_and_heater_off()

    def on_emergency_stop(self) -> None:
        self.run.on_emergency_stop()

    def on_abandoned(self, *, port_closes: bool = True) -> None:
        self.run.on_abandoned(port_closes=port_closes)

    def on_preheat_failed(self) -> None:
        self.run.on_preheat_failed()

    def on_preheat_stopped(self) -> None:
        self.run.on_preheat_stopped()

    def on_reset_outcome(self, outcome: ResetOutcome) -> None:
        self.run.on_reset_outcome(outcome)

    def on_heater_seen_off(self) -> None:
        self.run.on_heater_seen_off()

    def on_heater_seen_on(self) -> None:
        self.run.on_heater_seen_on()

    def on_voltages_seen(self) -> None:
        self.run.on_voltages_seen()

    def shutdown(self) -> None:
        self.run.shutdown()

    # ── the lamp ──

    def _lamp(self) -> Optional[LampConfig]:
        """The card of the tube chosen here."""
        return find_lamp(self.ctx.get_lamps() or [], self.lamp_panel.tube_type())

    def _judge_the_readings(self) -> None:
        """Stand the live values beside the heater and the powers of the tube
        they are of: that of the run that goes on, else the one chosen here. The
        powers are marked at the card, and at where a test ends itself."""
        lamp = self.ctx.get_tube_of_the_run() or self._lamp()
        if lamp is None:
            return
        cfg = self.ctx.get_app_config()
        self.live_panel.set_nominal_heater(lamp.uh, lamp.ih)
        self.live_panel.set_pa_limits(lamp.pa_max or 0.0, cfg.health_pa_safety_pct - PERCENT)
        self.live_panel.set_pg2_limits(lamp.pig2_max or 0.0, cfg.health_pig2_safety_pct - PERCENT)

    def _on_tube_changed(self, tube_type: str) -> None:
        self.run.on_tube_changed(tube_type)
        self.matching.on_tube_changed(tube_type)
        self.result.show_beside(tube_type)
        if self.result.measurement is not None and not (self.run.goes_on or self.run.waits_for_its_preheat):
            # (as the result does: "100 %, done" stood over another tube)
            self.run.say_done(self.result.is_of(tube_type))
        lamp = find_lamp(self.ctx.get_lamps() or [], tube_type)
        if lamp:
            # (its section comes first: the baseline is told of by it, and it
            # was that of the tube before)
            self.lamp_panel.apply_lamp(lamp)
        self.references.reload_type_refs(tube_type)
        self._look_at_the_baseline()
        self.references.tell_of_the_one_chosen()
        if lamp:
            self._judge_the_readings()
            self.plan.fill_from(lamp)
            self.plan.show_fields_of(lamp)
        self._card_of_the_plan = lamp
        self._filled_by_the_card.note()
        self._on_plan_changed()
        self.history.reload()

    def _on_lamp_id_edited(self, _text: str) -> None:
        """What follows an ID - its baseline, its records, the plan against
        its reference - reads files and fills the history: a third of a second
        in which every letter held the window. Typed, it is taken after a
        pause; put there by the program, at once."""
        if self.lamp_id_edit.isModified():
            self._id_typed.start(_ID_TAKEN_AFTER_MS)
        else:
            self._id_typed.stop()
            self._on_lamp_id_changed()

    def _take_the_typed_id(self) -> None:
        if self._id_typed.isActive():
            self._id_typed.stop()
            self._on_lamp_id_changed()

    def _on_lamp_id_changed(self) -> None:
        self._look_at_the_baseline()
        self.history.fill()
        # the personal reference is that of this lamp, with its own point
        self._validate_plan()

    def _look_at_the_baseline(self) -> None:
        """Whether the lamp of the panel has a baseline, and the name it was
        tested under, which is offered for the next record."""
        tube_type, lamp_id = self.lamp_panel.tube_type(), self.lamp_panel.typed_id()
        self._record_name.offer(self.references.look_at_the_baseline(tube_type, lamp_id)
                                or default_record_name(tube_type, lamp_id))

    def _look_at_the_baseline_again(self, *_args: object) -> None:
        """A baseline was made, replaced or taken away; or the other section of
        the tube is chosen, which is another tube with a baseline of its own:
        the next test is compared with what there is now, and the plan and the
        line of the reference say so. (All of it of the lamp on the panel, which
        may be the next one by now: it got the name of the lamp just tested, and
        was saved under it.)"""
        self._look_at_the_baseline()
        self._validate_plan()

    # ── its plan ──

    def _reset_plan_defaults(self) -> None:
        """The catalogue plan of the connection the plan is set to."""
        lamp = self._lamp()
        if lamp:
            self.plan.fill_from(lamp, tied=self.plan.is_tied)
            self._refresh_planned_info()

    def _on_plan_changed(self) -> None:
        self._refresh_planned_info()
        self._validate_plan()

    def _refresh_planned_info(self) -> None:
        if self.run.goes_on:
            # (the plan of the next test is laid out while this one goes on:
            # its rows took the place of those being measured)
            return
        lamp = self._lamp()
        if lamp:
            self.steps.show_the_plan(self.plan.steps(lamp, self.lamp_panel.anode()))
        else:
            self.steps.show_none()

    def _validate_plan(self) -> bool:
        """Judge the plan against the tube and its reference: whether a test
        may go by it."""
        lamp = self._lamp()
        reference = None
        if lamp:
            reference = self.references.resolve(lamp)
            # the line of the reference says the reference this plan is
            # checked against: a lamp ID, a connection or a screen offset
            # changes which one that is, and what it can be compared with
            self.references.tell_of(reference)
        good = self.plan.check(lamp, self.lamp_panel.anode(), reference)
        self.run.offer(good)
        return good

    def _put_the_lamp_of(self, record: Dict) -> None:
        """The tube, the ID and the date of a record; what it does not say
        stays as it stands."""
        index = self.tube_combo.findText(record.get("tube_type") or "")
        if index >= 0:
            self.tube_combo.setCurrentIndex(index)
        lamp_id = record.get("lamp_id")
        if lamp_id:
            self.lamp_id_edit.setText(lamp_id)
            self.lamp_panel.set_mfg_date(str(record.get("mfg_date") or ""))

    def _put_the_section(self, an: Optional[int]) -> None:
        button = self.anode_group.button(int(an)) if an else None
        if button:
            button.setChecked(True)

    def _load_plan_from_measurement(self, entry: Dict) -> None:
        """The test of a row, to be made again: its tube, its lamp and its
        plan."""
        plan = entry.get("measurement_plan") or {}
        self._put_the_lamp_of(entry)
        self._record_name.take(entry.get("name"), entry.get("tube_type", ""), entry.get("lamp_id", ""))
        self.plan.load(plan)
        self._put_the_section(plan.get("an"))
        # (what the baseline says is of the section just set)
        self._look_at_the_baseline()
        self._on_plan_changed()

    def note_the_scan(self, record: Dict) -> None:
        """A scan has ended: its lamp is on the tester, and a test of it may be
        next. (Kept when the curves are taken off the plots, or when the panel of
        the Measure tab has gone on to another lamp.)"""
        self._scan = record
        self._offer_the_lamp_of_the_scan()

    def _offer_the_lamp_of_the_scan(self) -> None:
        tube_type = (self._scan or {}).get("tube_type") or ""
        self.from_scan_btn.setEnabled(self.tube_combo.findText(tube_type) >= 0)

    def _take_the_lamp_of_the_scan(self) -> None:
        self._put_the_lamp_of(self._scan)
        self._put_the_section(get_section({"data": self._scan}))
        self._look_at_the_baseline_again()

    # ── a test of it ──

    def _start_test(self, preheated: bool = False) -> None:
        """*preheated* — the preheat this test asked for has just run."""
        if self.run.waits_for_its_preheat:
            return
        validated = self._validate_test_inputs()
        if validated is None:
            return
        lamp, lamp_id, name, client = validated
        if (not self._may_drive_the_tester()
                or not self.run.heater_is_ready(client, lamp, preheated)
                or not self._may_drive_the_tester()
                or not self.run.is_free()):
            return
        ref = self.references.resolve(lamp)
        self.references.tell_of(ref)
        self._launch_health_worker(client, lamp, lamp_id, name, ref)

    def _validate_test_inputs(self) -> Optional[Tuple[LampConfig, str, str, LM19Serial]]:
        """Run pre-flight checks for ``_start_test``.

        Returns ``(lamp, lamp_id, name, client)`` on success. Returns
        ``None`` and shows a warning dialog if any check fails.
        """
        self._take_the_typed_id()
        if not self._validate_plan():
            QMessageBox.warning(self, t("msg.Error"), t("health.Plan_invalid_start"))
            return None
        if not self._may_drive_the_tester():
            return None
        lamp, lamp_id = self._lamp(), self.lamp_panel.lamp_id()
        name = self.lamp_panel.name() or default_record_name(self.lamp_panel.tube_type(), lamp_id)
        if not lamp:
            QMessageBox.warning(self, t("msg.Lamp"), t("msg.No_lamp_selected"))
            return None
        client = self.ctx.get_client()
        if not port_is_open(self, client):
            return None
        if not self._may_file_under(lamp_id) or not self._may_test_this_tube(lamp):
            return None
        return lamp, lamp_id, name, client

    def _may_drive_the_tester(self) -> bool:
        """Asked before the questions of a test, and once more after them:
        under one that waits the emergency stop is pressed."""
        return may_command(self, t("health.Quick_test"), "Health test blocked",
                           locked=self.ctx.get_write_locked(), owner=self.ctx.get_hw_busy())

    def _may_file_under(self, lamp_id: str) -> bool:
        return self.lamp_panel.may_be_filed(t("health.Quick_test"), t("health.No_lamp_id", id=lamp_id))

    def _may_test_this_tube(self, lamp: LampConfig) -> bool:
        """Whether a test of *lamp* may begin, as the plan stands: its tube is
        chosen here and that of a scan on the other tab, and one socket holds
        one of them. An EL84 warmed up there was tested by the plan and the
        limits of the 6AC7 this list begins with. What has been answered is
        not asked again until something of it changes: a box of one type is
        tested tube by tube, and a test goes on by itself after its preheat."""
        other = self.ctx.get_current_tube_type()
        ua, anode = float(self.plan.ua_target.value()), self.lamp_panel.anode()
        asked = (lamp.tube_type, other, ua, anode)
        if asked == self._agreed_to:
            return True
        if other and other != lamp.tube_type:
            if QMessageBox.question(
                    self, t("health.Quick_test"),
                    t("health.Another_tube_chosen", tube=lamp.tube_type, other=other, tab=t("tab.Measure")),
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return False
            log.warning("Health test of %s, while %s is chosen for a scan", lamp.tube_type, other)
        if not may_run_by_its_card(self, lamp, ua, anode):
            return False
        self._agreed_to = asked
        return True

    def _launch_health_worker(self, client: LM19Serial, lamp: LampConfig, lamp_id: str, name: str,
                              ref: Dict) -> None:
        """Begin a test on a tab that shows nothing of the one before."""
        # the live view, over the steps of the plan of this test
        self._refresh_planned_info()
        self.steps.begin()
        # The result of the test before is not this one's: a test that is
        # stopped leaves no result, and the panel must not show another
        # tube's under the tube now selected.
        self._show_no_result()
        self.run.launch(client, AskedTest(
            lamp=lamp, lamp_id=lamp_id, name=name, mfg_date=self.lamp_panel.mfg_date(),
            reference_mode=self.references.mode(), reference=ref,
            emission_enabled=self.plan.emission_enabled.isChecked(),
            plan=self.plan.measurement_plan(lamp, self.lamp_panel.anode())))

    def _on_test_finished(self, measurement: Dict) -> None:
        tube_type = str(measurement.get("tube_type", self.tube_combo.currentText()))
        lamp_id = str(measurement.get("lamp_id", self.lamp_panel.lamp_id()))
        # A failed save is recoverable (Retry /
        # Save As / keep in-memory); the in-memory result below stays
        # visible either way — the label above already says "Completed".
        save_with_recovery(
            self,
            lambda: save_health_measurement(tube_type, lamp_id, measurement),
            measurement,
            suggested_filename(tube_type, lamp_id,
                               str(measurement.get("timestamp", ""))),
        )
        self.result.measurement = measurement
        self.history.reload()
        # (another tube may have been chosen while it ran)
        self.result.show_beside(self.tube_combo.currentText())
        self.steps.show_a_record(measurement.get("measurement_points") or [])
        # the row chosen is the one whose result and steps are shown
        self.history.choose([record_of(measurement)], look_at_it=True)
        self.references.take_the_test(tube_type, lamp_id, measurement, self.ctx.get_app_config())

    # ── a stored test ──

    def _on_record_chosen(self, entry: Dict) -> None:
        self.steps.show_a_record(entry.get("measurement_points") or [])
        # ... and its result stands on the panel, called by its lamp
        self.result.measurement = entry
        self.result.show_test(entry)

    def _on_tests_deleted(self, entries: Sequence[Dict], kept: Sequence[Dict]) -> None:
        """The result of a test that is gone goes with it: it stood on the
        panel, and a reference of the type could be made of it."""
        shown = self.result.measurement
        gone = {record_of(entry) for entry in entries} - {record_of(entry) for entry in kept}
        if shown is None or record_of(shown) not in gone:
            return
        self._show_no_result()
        if not (self.run.goes_on or self.run.waits_for_its_preheat):
            self.run.say_done(False)
            self._refresh_planned_info()

    def _back_to_the_process(self) -> None:
        """The way back from a stored test to the one that goes on, which has
        no result yet."""
        self._show_no_result()
        self.steps.show_the_test()

    def _show_no_result(self) -> None:
        """... nor is a row of the history the one that is shown: left chosen, a
        click on it told nobody, and its result could not be had back."""
        self.result.forget()
        self.history.choose([])

    def _save_as_type_ref(self) -> None:
        """Of the test shown: of none, or of one of another tube, which is not
        shown, there is nothing to make it of."""
        shown = self.result.is_of(self.tube_combo.currentText())
        self.references.save_as_type_ref(self.result.measurement if shown else None)

    def _send_to_manual(self, entry: Dict) -> None:
        """Send measurement conditions to Manual tab."""
        conditions = entry.get("conditions") or {}
        if conditions and self.on_load_to_manual:
            self.on_load_to_manual(conditions, str(entry.get("tube_type") or ""))
