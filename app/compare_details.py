"""What the Compare tab tells of the measurement whose row is selected."""

from __future__ import annotations

from typing import Dict, List, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QResizeEvent
from PySide6.QtWidgets import (
    QFormLayout, QGroupBox, QLabel, QPlainTextEdit, QSizePolicy, QSplitter, QVBoxLayout, QWidget,
)

from app.compare_words import none_measured, srk_words
from app.widget_factory import FreeTextLabel
from i18n_setup import t
from lm19.constants import TOPOLOGY_TRIODE
from lm19.import_helpers import IMPORTED_AT_KEY
from lm19.label_formats import NO_VALUE, tracked_screen_text
from lm19.measurements import get_ug2_mode
from lm19.plotting.grids import offset_of_a_run


# ── module local constants ──
# In a window of the size the program opens with the zone and the S/R/K take two
# lines each: farther apart they take their height from the plot below.
_BETWEEN_THE_LINES_PX = 2


def _beside_the_anode(scan: Dict, points: List[Dict]) -> str:
    """A screen that went with the anode, and how far from it, where it was not
    on it."""
    offset, measured = offset_of_a_run(scan, points)
    told = t('compare.Track_Ua')
    return f"{told}: {tracked_screen_text(offset, measured)}" if round(offset) else told


def _read_at_the_heater(entry: Dict) -> float:
    """The heater voltage of the points of an import; 0 - they have none."""
    if not (entry.get("data") or {}).get(IMPORTED_AT_KEY):
        return 0.0
    read = sorted(point["uh"] for point in entry.get("points", []) if point.get("uh"))
    return round(read[len(read) // 2], 2) if read else 0.0


def _scan_range(scan: Dict, axis: str) -> str:
    """The range of an axis of a scan as ``"start..stop / step V"``, of points
    kept by hand - they have no step - from the lowest to the highest; a dash
    where there is none."""
    span = scan.get(axis) or {}
    start, stop, step = span.get("start") or 0, span.get("stop") or 0, span.get("step") or 0
    if step:
        return t("compare.Range_scan_v", start=start, stop=stop, step=step)
    if not start and not stop:
        return NO_VALUE
    return t("compare.Range_by_hand_v",
             volts=f"{start:g}" if start == stop else f"{start:g}..{stop:g}")


class _Figures(QWidget):
    """The lines of the details. A value that goes on to the next line takes
    two, and a splitter does not ask how high a part of it has to be at the width
    it gives it: they were cut in half."""

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.give_the_lines_room()

    def give_the_lines_room(self) -> None:
        self.setMinimumHeight(self.layout().heightForWidth(self.width()))


class DetailsBox(QGroupBox):
    """A dash stands for what a measurement does not tell, and everywhere
    while no row is selected."""

    def __init__(self) -> None:
        super().__init__(t('compare.Details'))
        self.lamp = FreeTextLabel(NO_VALUE)
        self.name = FreeTextLabel(NO_VALUE)
        self.points = QLabel(NO_VALUE)
        self.ua = QLabel(NO_VALUE)
        self.ug1 = QLabel(NO_VALUE)
        self.ug2 = QLabel(NO_VALUE)
        self.heater = QLabel(NO_VALUE)
        self.zone = QLabel(NO_VALUE)
        self.srk = QLabel(NO_VALUE)
        # (a value goes on to the next line rather than widening the window)
        for value in (self.ua, self.ug1, self.ug2, self.heater, self.zone, self.srk):
            value.setWordWrap(True)
        self._ug2_label = QLabel(t("common.Label_colon", label=t("common.Ug2")))
        self.description = QPlainTextEdit()
        self.description.setReadOnly(True)
        self.description.setPlaceholderText(NO_VALUE)
        self.description.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.description.setMinimumHeight(22)  # about one text line
        self._lay_out()

    def _lay_out(self) -> None:
        self._figures = figures = _Figures()
        form = QFormLayout(figures)
        form.setContentsMargins(0, 0, 0, 0)
        form.setVerticalSpacing(_BETWEEN_THE_LINES_PX)
        form.addRow(t('compare.Lamp'), self.lamp)
        form.addRow(t('compare.Name'), self.name)
        form.addRow(t('compare.Points'), self.points)
        form.addRow(t("common.Label_colon", label=t("common.Ua")), self.ua)
        form.addRow(t("common.Label_colon", label=t("common.Ug1")), self.ug1)
        form.addRow(self._ug2_label, self.ug2)
        form.addRow(t('compare.Heater'), self.heater)
        form.addRow(t('compare.Zone'), self.zone)
        form.addRow(t("compare.SRK"), self.srk)

        described = QWidget()
        described_layout = QVBoxLayout(described)
        described_layout.setContentsMargins(0, 0, 0, 0)
        described_layout.setSpacing(2)
        described_layout.addWidget(QLabel(t('compare.Description')))
        described_layout.addWidget(self.description)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(figures)
        splitter.addWidget(described)
        splitter.setChildrenCollapsible(False)
        # Keep details block compact; give extra height to Description.
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([260, 28])
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(4)
        layout.addWidget(splitter)
        expanding = QSizePolicy.Policy.Expanding
        for widget in (self, self.description, described, splitter):
            widget.setSizePolicy(expanding, expanding)
        figures.setSizePolicy(expanding, QSizePolicy.Policy.Maximum)
        self.setMinimumSize(0, 0)

    def show_none(self) -> None:
        for value in (self.lamp, self.name, self.points, self.ua, self.ug1, self.ug2,
                      self.heater, self.zone, self.srk):
            value.setText(NO_VALUE)
        self.description.setPlainText(NO_VALUE)
        self._figures.give_the_lines_room()

    def show_entry(self, entry: Optional[Dict]) -> None:
        """The measurement of a row; None - no row is selected."""
        if entry is None:
            self.show_none()
            return
        data = entry.get("data", {})
        scan, zone = data.get("scan", {}), data.get("zone", {})
        self.lamp.setText(f"{entry.get('lamp_type', NO_VALUE)} / {entry.get('lamp_id', NO_VALUE)}")
        self.name.setText(entry.get("name", NO_VALUE) or NO_VALUE)
        self.description.setPlainText(str(data.get("description", "")).strip() or NO_VALUE)
        self.points.setText(str(len(entry.get("points", []))))
        self.ua.setText(_scan_range(scan, "ua"))
        self.ug1.setText(_scan_range(scan, "ug1"))
        self._show_the_screen(entry, scan)
        # (what it was set to; the file of another program says what was read)
        uh, ih = (scan.get("uh") or _read_at_the_heater(entry)), scan.get("ih", 0)
        if uh > 0:
            self.heater.setText(t("compare.Heater_Uh", value=uh))
        elif ih > 0:
            self.heater.setText(t("compare.Heater_Ih", value=ih))
        else:
            self.heater.setText(NO_VALUE)
        self.zone.setText(t(
            "compare.Zone_line",
            **{bound: zone.get(bound, 0) for bound in ("ua_min", "ua_max", "ug1_min", "ug1_max")})
            if zone else NO_VALUE)
        srk = srk_words(entry)
        self.srk.setText(NO_VALUE if none_measured(srk) else t("compare.SRK_line", **srk))
        self._figures.give_the_lines_room()

    def _show_the_screen(self, entry: Dict, scan: Dict) -> None:
        """A triode has none."""
        has_a_screen = get_ug2_mode(entry) != TOPOLOGY_TRIODE
        self._ug2_label.setVisible(has_a_screen)
        self.ug2.setVisible(has_a_screen)
        if has_a_screen:
            self.ug2.setText(_beside_the_anode(scan, entry.get("points", []))
                             if scan.get("ug2_track_ua", False) else _scan_range(scan, "ug2"))
