"""What a Health test compares a tube with: the values of its card, a reference
of its type, or the first test of the lamp itself."""

from __future__ import annotations

import datetime as dt
import logging
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence, Tuple

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QMessageBox, QPushButton, QToolButton, QWidget,
)

from app.export_manager import failure_text
from app.health_history import bad_reference_values_text, reference_no_values_line, reference_title
from app.health_record_name import own_record_name
from app.match_words import figure_names
from app.stage_text import LIST_SEPARATOR_KEY
from app.ui_theme import apply_tight
from i18n_setup import t
from lm19.config import LampConfig
from lm19.health import begun_before_it_was_warm, plan_mode, plan_screen_offset, recorded_heater_off
from lm19.health_hold import drift_of
from lm19.health_refs import (
    REFERENCE_KIND_DATASHEET,
    REFERENCE_KIND_PERSONAL,
    REFERENCE_KIND_TYPE,
    REFERENCE_NO_VALUES_KEY,
    REFERENCE_SCREEN_AWAY_KEY,
    REFERENCE_SOURCE_MEASURED,
    baseline_from_measurement,
    build_reference_from_measurement,
    delete_personal_baseline,
    delete_type_ref,
    get_active_type_ref,
    lacks_as_a_reference,
    list_type_refs,
    load_personal_baseline,
    resolve_reference,
    save_personal_baseline,
    save_type_ref,
    section_measured,
    set_active_type_ref,
    unreadable_baseline,
)
from lm19.label_formats import CROSS_SIGN, NO_VALUE, PARTS_SEPARATOR, warned, when_text

if TYPE_CHECKING:
    from app.health_plan import PlanBox
    from app.lamp_panel import LampPanel
    from lm19.app_config import AppConfig

log = logging.getLogger(__name__)

# ── module local constants ──
# The sections a tube has, of two systems in one envelope.
_SECTIONS = (1, 2)


def _makes_a_baseline(measurement: Dict, cfg: AppConfig) -> bool:
    """Whether the first test of a lamp may stand for it from now on by
    itself. One without a current or a slope compares with nothing, and
    beside one of a cold cathode every later test reads as better than
    the lamp has ever been. Nor does one that is to be repeated, for the
    current of its tube had not settled."""
    lacks = lacks_as_a_reference(measurement)
    if lacks:
        log.warning("Health: no baseline is made of a test without %s", ", ".join(lacks))
    heater = recorded_heater_off(measurement)
    if heater is not None:
        log.warning("Health: no baseline is made of a test on a heater of %.0f %%", heater.pct)
    unwarmed = begun_before_it_was_warm(measurement)
    if unwarmed:
        log.warning("Health: no baseline is made of a test begun before the tube was warm")
    drift = drift_of(measurement)
    unsettled = drift is not None and abs(drift.pct) > cfg.health_drift_mark_pct
    if unsettled:
        log.warning("Health: no baseline is made of a test in which the current went by %+.1f %%", drift.pct)
    return not lacks and heater is None and not unwarmed and not unsettled


class ReferenceBox(QGroupBox):
    """Which reference a test goes by, and what there is to choose from: the
    references of the type and the baseline of the lamp are made, made active
    and taken away here. The box is that of all a test is asked for."""

    # a test will be compared with another one: the plan is to be judged by it
    changed = Signal()
    # a baseline was made, replaced or taken away
    baseline_changed = Signal()

    def __init__(self, lamp_panel: LampPanel, plan: PlanBox, get_lamp: Callable[[], Optional[LampConfig]],
                 options: Sequence[QWidget]) -> None:
        """*get_lamp* - the card of the tube on the panel; *options* - what else
        a test is asked for, set in the same box."""
        super().__init__(t("health.Setup"))
        self._panel = lamp_panel
        self._plan = plan
        self._get_lamp = get_lamp
        self._build(options)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        self.type_ref_combo.currentIndexChanged.connect(self._on_type_ref_chosen)
        self.delete_btn.clicked.connect(self._delete_type_ref)
        self.set_active_btn.clicked.connect(self._set_active_type_ref)

    def _build(self, options: Sequence[QWidget]) -> None:
        self.mode_combo = QComboBox()
        self.mode_combo.addItem(t("health.RefMode_datasheet"), REFERENCE_KIND_DATASHEET)
        self.mode_combo.addItem(t("health.RefMode_type"), REFERENCE_KIND_TYPE)
        self.mode_combo.addItem(t("health.RefMode_personal"), REFERENCE_KIND_PERSONAL)
        self.mode_combo.setToolTip(t("tip.Health_reference_mode"))
        self.type_ref_combo = QComboBox()
        self.type_ref_combo.setToolTip(t("tip.Health_type_ref"))
        self.delete_btn = QToolButton()
        self.delete_btn.setText(CROSS_SIGN)
        # (a row a pixel higher takes it from a button below, and cuts its text)
        self.delete_btn.setMaximumHeight(self.type_ref_combo.sizeHint().height())
        self.delete_btn.setToolTip(t("tip.Health_delete_type_ref"))
        self.baseline_info = QLabel(t("health.Baseline_none"))
        self.ref_info = QLabel(t("health.Reference_none"))
        self.ref_info.setWordWrap(True)
        # (these two stand among the buttons of the test)
        self.save_btn = QPushButton(t("health.Save_as_type_ref"))
        self.save_btn.setToolTip(t("tip.Health_save_type_ref"))
        self.set_active_btn = QPushButton(t("health.Set_active"))
        self.set_active_btn.setToolTip(t("tip.Health_set_active"))

        mode_row = QHBoxLayout()
        mode_row.addWidget(self.mode_combo)
        mode_row.addWidget(QLabel(t("health.Type_ref")))
        mode_row.addWidget(self.type_ref_combo, 1)
        mode_row.addWidget(self.delete_btn)
        options_row = QHBoxLayout()
        for option in options:
            options_row.addWidget(option)
        options_row.addStretch(1)
        info_row = QHBoxLayout()
        info_row.addWidget(self.baseline_info)
        info_row.addWidget(self.ref_info, 1)
        form = QFormLayout(self)
        apply_tight(form)
        form.addRow(t("health.Reference_mode"), mode_row)
        form.addRow("", options_row)
        form.addRow("", info_row)

    # ── the one a test goes by ──

    def mode(self) -> str:
        return str(self.mode_combo.currentData())

    def resolve(self, lamp: LampConfig) -> Dict:
        """What a test of *lamp* by the plan as it stands is compared with."""
        mode, an = self.mode(), self._panel.anode()
        plan = self._plan.measurement_plan(lamp, an)
        return resolve_reference(
            mode,
            lamp.tube_type,
            self._panel.typed_id(),
            # (the list is of any use in its own mode alone: a lamp without a
            # baseline goes by the active reference of its type)
            self.type_ref_combo.currentData() if mode == REFERENCE_KIND_TYPE else None,
            lamp,
            datasheet_label=t("health.RefMode_datasheet"),
            type_median_label=t("health.Type_median"),
            # the catalogue values are those of the connection the plan
            # tests the tube in — with the screen where the plan sets it
            tube_mode=plan_mode(plan, lamp),
            screen_offset_v=plan_screen_offset(plan, lamp),
            an=an,
        )

    def tell_of(self, reference: Optional[Dict]) -> None:
        """The line that names it, and what of it no tube can be compared
        with."""
        if not reference:
            self.ref_info.setText(t("health.Reference_none"))
            return
        when = when_text(str(reference.get("timestamp") or ""))
        lines = [t("health.Reference_line_measured", label=reference_title(reference), when=when) if when
                 else t("health.Reference_line", label=reference_title(reference))]
        if reference.get(REFERENCE_NO_VALUES_KEY):
            lines.append(reference_no_values_line(
                self._panel.tube_type(), reference.get(REFERENCE_SCREEN_AWAY_KEY)))
        # values of the reference no tube can have were taken out of it
        bad = bad_reference_values_text(reference)
        if bad:
            lines.append(bad)
        self.ref_info.setText("\n".join(lines))

    def tell_of_the_one_chosen(self) -> None:
        lamp = self._get_lamp()
        self.tell_of(self.resolve(lamp) if lamp else None)

    def _on_mode_changed(self) -> None:
        self._offer_the_type_refs()
        self.tell_of_the_one_chosen()
        self.changed.emit()

    def _on_type_ref_chosen(self) -> None:
        """Another reference is another operating point to stand at."""
        self.tell_of_the_one_chosen()
        self.changed.emit()

    # ── the references of the type ──

    def reload_type_refs(self, tube_type: str) -> None:
        """The references of the type, the active one chosen: it is the one
        tests go by until another is picked. The newest stood there instead,
        and a test was compared with it whichever had been made active."""
        refs = list_type_refs(tube_type)
        self.type_ref_combo.clear()
        for ref in refs:
            ref_id = str(ref.get("id", ""))
            # (made of the same lamp, they have one name: the day tells them)
            label = PARTS_SEPARATOR.join(filter(None, (
                str(ref.get("label", ref_id)), when_text(str(ref.get("timestamp") or "")))))
            if ref.get("active"):
                label += t("health.Active_suffix")
            self.type_ref_combo.addItem(label, ref_id)
        active = next((at for at, ref in enumerate(refs) if ref.get("active")), 0)
        if refs:
            self.type_ref_combo.setCurrentIndex(active)
        self._offer_the_type_refs()

    def _offer_the_type_refs(self) -> None:
        """Of any use while a test is compared with one of them."""
        in_use = self.mode() == REFERENCE_KIND_TYPE
        self.type_ref_combo.setEnabled(in_use)
        for button in (self.set_active_btn, self.delete_btn):
            button.setEnabled(in_use and self.type_ref_combo.count() > 0)

    def _delete_type_ref(self) -> None:
        """At the word of the user, twice asked for: by the button and here."""
        tube_type, ref_id = self._panel.tube_type(), self.type_ref_combo.currentData()
        if not ref_id or QMessageBox.question(
                self, t("health.Delete_type_ref"),
                t("health.Delete_type_ref_confirm", name=self.type_ref_combo.currentText(), tube=tube_type),
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        if not delete_type_ref(tube_type, str(ref_id)):
            QMessageBox.warning(self, t("msg.Error"), t("health.Type_ref_not_deleted"))
        self.reload_type_refs(tube_type)
        self.changed.emit()

    def _set_active_type_ref(self) -> None:
        tube_type, ref_id = self._panel.tube_type(), self.type_ref_combo.currentData()
        if not tube_type or not ref_id:
            return
        self._is_saved(lambda: set_active_type_ref(tube_type, str(ref_id)))
        self.reload_type_refs(tube_type)
        self.tell_of_the_one_chosen()

    def save_as_type_ref(self, measurement: Optional[Dict]) -> None:
        """A reference of its type is made of this test."""
        if measurement is None:
            QMessageBox.warning(self, t("msg.Save"), t("health.No_result_to_save_ref"))
            return
        tube_type = str(measurement.get("tube_type", self._panel.tube_type()))
        name = str(measurement.get("name", "")).strip() or f"{tube_type}_ref"
        ref_id = f"{name}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}".replace(" ", "_")
        payload = {
            "id": ref_id,
            "label": name,
            "tube_type": tube_type,
            "active": get_active_type_ref(tube_type) is None,
            # (the day the tube was measured: made of a test of March it said
            # "measured today")
            "timestamp": (str(measurement.get("timestamp") or "")
                          or dt.datetime.now().isoformat(timespec="seconds")),
            "source": REFERENCE_SOURCE_MEASURED,
            "conditions": measurement.get("conditions", {}),
            "measurement_plan": measurement.get("measurement_plan") or {},
            "reference": build_reference_from_measurement(measurement),
        }
        if self._is_saved(lambda: save_type_ref(tube_type, ref_id, payload)):
            self.reload_type_refs(tube_type)
            QMessageBox.information(self, t("msg.Save"), t("health.Type_ref_saved"))

    def _is_saved(self, save: Callable[[], object]) -> bool:
        """Write a reference; one that cannot be written is told of."""
        try:
            save()
        except OSError as exc:
            log.exception("Failed to save a reference")
            QMessageBox.warning(self, t("msg.Save"),
                                t("health.Reference_not_saved", error=failure_text(exc)))
            return False
        return True

    # ── the baselines of the lamps ──

    def look_at_the_baseline(self, tube_type: str, lamp_id: str) -> str:
        """Say whether the lamp of the panel has a baseline - of a tube of two
        systems, the section chosen there has. Returned is the name it was
        tested under, "" for none: the name is the lamp's, whichever of its
        sections has a baseline. (A lamp without an ID has none.)"""
        if not lamp_id:
            self.baseline_info.setText(t("health.Baseline_not_found"))
            self.baseline_info.setToolTip("")
            return ""
        an = self._panel.anode()
        of_sections = {section: load_personal_baseline(tube_type, lamp_id, section)
                       for section in _SECTIONS}
        baseline = of_sections.get(an)
        spoiled = None if baseline else unreadable_baseline(tube_type, lamp_id, an)
        if baseline:
            said = t("health.Baseline_found", timestamp=when_text(str(baseline.get("timestamp") or "")))
        elif spoiled is not None:
            said = warned(t("health.Baseline_unreadable"))
        else:
            said = t("health.Baseline_not_found")
        lamp = self._get_lamp()
        if lamp is not None and lamp.anodes > 1:
            said += f" ({t('report.Section', an=an)})"
        self.baseline_info.setText(said)
        self.baseline_info.setToolTip("" if spoiled is None else str(spoiled))
        names = (own_record_name((held or {}).get("name"), lamp_id)
                 for held in (baseline, *of_sections.values()))
        return next(filter(None, names), "")

    def take_the_test(self, tube_type: str, lamp_id: str, measurement: Dict, cfg: AppConfig) -> None:
        """The first test of a lamp - of a section of it - makes its baseline."""
        an = section_measured(measurement)
        baseline = load_personal_baseline(tube_type, lamp_id, an)
        spoiled = unreadable_baseline(tube_type, lamp_id, an)
        if spoiled is not None:
            QMessageBox.warning(self, t("health.Quick_test"),
                                t("health.Baseline_unreadable_kept", path=str(spoiled)))
        elif not baseline and _makes_a_baseline(measurement, cfg):
            self._keep_as_the_baseline(tube_type, lamp_id, measurement)

    def make_it_the_baseline(self, entry: Dict) -> None:
        """The test of a row as what its lamp is compared with from now on, at
        the word of the user: the first test, which becomes it by itself, may
        have been a bad one."""
        tube_type, lamp_id = str(entry.get("tube_type") or ""), str(entry.get("lamp_id") or "")
        title = t("health.ctx_Make_baseline")
        lacks = lacks_as_a_reference(entry)
        if lacks:
            QMessageBox.warning(self, title, t("health.Baseline_lacks", figures=figure_names(lacks)))
            return
        held = load_personal_baseline(tube_type, lamp_id, section_measured(entry))
        if held is not None and QMessageBox.question(
                self, title, t("health.Baseline_replace_confirm", lamp=lamp_id,
                               was=when_text(str(held.get("timestamp") or "")) or NO_VALUE,
                               now=when_text(str(entry.get("timestamp") or ""))),
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        self._keep_as_the_baseline(tube_type, lamp_id, entry)

    def _keep_as_the_baseline(self, tube_type: str, lamp_id: str, measurement: Dict) -> None:
        payload = {**baseline_from_measurement(measurement), "tube_type": tube_type, "lamp_id": lamp_id}
        if self._is_saved(lambda: save_personal_baseline(tube_type, lamp_id, payload)):
            self.baseline_changed.emit()

    @staticmethod
    def _baselines_made_of(entries: Sequence[Dict]) -> List[Tuple[str, str, int]]:
        """The baselines (tube type, lamp, section) that were made of these
        tests."""
        made = []
        for entry in entries:
            lamp = (str(entry.get("tube_type") or ""), str(entry.get("lamp_id") or ""), section_measured(entry))
            held = load_personal_baseline(*lamp)
            if held is not None and held.get("timestamp") == entry.get("timestamp"):
                made.append(lamp)
        return made

    def on_tests_deleted(self, entries: Sequence[Dict], kept: Sequence[Dict]) -> None:
        """Of the tests the user had deleted (but for those *kept*) baselines
        may have been made: left without a word, the figures of a bad test
        went on being what every later one was compared with."""
        staying = self._baselines_made_of(kept)
        baselines = [baseline for baseline in self._baselines_made_of(entries) if baseline not in staying]
        title = t("health.ctx_Delete_title")
        if not baselines or QMessageBox.question(
                self, title,
                t("health.Baseline_of_the_deleted", lamps=t(LIST_SEPARATOR_KEY).join(
                    dict.fromkeys(lamp_id for _tube, lamp_id, _an in baselines))),
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        left = [lamp_id for tube, lamp_id, an in baselines if not delete_personal_baseline(tube, lamp_id, an)]
        if left:
            QMessageBox.warning(self, title, t("health.Type_ref_not_deleted"))
        self.baseline_changed.emit()
