"""The settings of a scan in a file of the user's: saved as the controls of the
window stand, and put back into them. What the file holds and under what names:
``lm19.scan_settings``.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Tuple

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QAbstractButton, QComboBox, QDoubleSpinBox, QFileDialog, QMessageBox, QWidget

from app.export_manager import failure_text
from i18n_setup import t
from lm19.io_utils import RecordUnreadable, read_json, write_json
from lm19.label_formats import NO_VALUE, PARTS_SEPARATOR
from lm19.scan_settings import (
    Place, absent_from, file_of, settings_problems, unknown_settings, values_of,
)
from lm19.schema import SETTINGS_SCHEMA_VERSION, _check_schema_version, stamp_schema_version

log = logging.getLogger(__name__)

# ── module local constants ──
_SETTINGS_LABEL = "settings"
# The places of the file with something of their own to them: the tube, its
# heater, the level of the screen the maps are drawn at.
_TUBE: Place = ("lamp_type",)
_UH: Place = ("scan", "uh")
_IH: Place = ("scan", "ih")
_LEVEL: Place = ("plot", "ug2_calc")
# What is of the tube of the file and of no other.
_OF_THE_TUBE: Tuple[Place, ...] = (_UH, _IH, ("preheat", "warmup_s"))
# What the window calls the sections of the file.
_SECTIONS: Dict[Place, Tuple[str, ...]] = {
    ("scan",): ('scan.Scan_ranges',),
    ("scan", "ua"): ('common.Ua',),
    ("scan", "ug1"): ('common.Ug1',),
    ("scan", "ug2"): ('common.Ug2',),
    ("srk",): ('zone.SRK_zone',),
    ("srk", "zone"): ('zone.SRK_zone',),
    ("preheat",): ('heat.Heater_preheat',),
    ("plot",): ('plot.Plot_options',),
}
_COLONS = ":： "         # what a caption ends with, in the languages of the window
_SAME_FIGURE = 1e-9


# ── a value of the file, and its control ──

@dataclass(frozen=True)
class _Setting:
    """A value of the settings file where it stands in the window."""

    label: str                              # what the window calls it
    read: Callable[[], object]
    put: Callable[[object], object]         # as far as its control takes it
    why: Callable[[object], str]            # why what was asked for does not stand
    takes: Callable[[object], bool] = lambda _asked: True       # as it is written


def _in_words(*keys: str) -> str:
    """What the window calls a value: the captions that lead to it, without
    their colons."""
    return PARTS_SEPARATOR.join(t(key).rstrip(_COLONS) for key in keys)


def _written(value: object) -> str:
    """A value as the user would write it: 6.4, not 6.3999999999999995."""
    if value == "":
        return NO_VALUE
    return f"{value:.10g}" if isinstance(value, float) else str(value)


def _is_the_same(asked: object, stands: object) -> bool:
    if isinstance(asked, (int, float)) and isinstance(stands, (int, float)):
        return math.isclose(asked, stands, abs_tol=_SAME_FIGURE)
    # (an empty text asks for nothing: the file was saved with nothing there)
    return asked == "" or str(asked) == str(stands)


def _setting_at(control: object, label: str) -> _Setting:
    """A value of the file in its control: a field, a check box, a list, or
    the buttons of a choice by the words the file has for them."""
    if isinstance(control, dict):
        return _Setting(
            label, lambda: next((word for word, button in control.items() if button.isChecked()), ""),
            lambda word: word in control and control[word].setChecked(True),
            lambda _asked: t('msg.Settings_why_word', words=", ".join(control)))
    if isinstance(control, QComboBox):
        def choose(item: object) -> None:
            at = control.findText(str(item))
            if at >= 0:
                control.setCurrentIndex(at)
        return _Setting(label, control.currentText, choose, lambda _asked: t('msg.Settings_why_level'))
    if isinstance(control, QAbstractButton):
        return _Setting(label, control.isChecked, control.setChecked, lambda _asked: "")

    def put(asked: float) -> None:
        within = max(control.minimum(), min(control.maximum(), asked))
        control.setValue(type(control.value())(within))

    def takes(asked: float) -> bool:
        return control.minimum() <= asked <= control.maximum()

    def why(asked: float) -> str:
        if not takes(asked):
            return t('msg.Settings_why_range', low=f"{control.minimum():g}",
                     high=f"{control.maximum():g}")
        decimals = control.decimals() if isinstance(control, QDoubleSpinBox) else 0
        return t('msg.Settings_why_rounded', step=f"{10.0 ** -decimals:g}")

    return _Setting(label, control.value, put, why, takes)


# ── the file ──

class ScanSettingsFile:
    """Saves the settings that stand in the controls, and loads them."""

    def __init__(self, window: QWidget, controls: Mapping[Place, Tuple], *,
                 chosen_level: Callable[[], str], screen_mode_is_set: Callable[[], None]) -> None:
        """``controls`` — by the place of a value in the file the control it
        stands in (or the buttons of a choice by the words the file has for
        them), and the keys of the captions that lead to it.

        ``chosen_level`` — the level the user has put the list of them on: the
        one the program has put it on is nobody's setting.
        ``screen_mode_is_set`` — the fields of the screen follow a click on its
        mode, not its state: they are to be shown by hand."""
        self._window = window
        self._controls = controls
        self._chosen_level = chosen_level
        self._screen_mode_is_set = screen_mode_is_set
        self._tubes: QComboBox = controls[_TUBE][0]

    def _settings(self) -> Dict[Place, _Setting]:
        return {place: _setting_at(control, _in_words(*words))
                for place, (control, *words) in self._controls.items()}

    def save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self._window, t('msg.Save_scan_settings'), "", t('msg.JSON_filter'))
        if not path:
            return
        values = {place: setting.read() for place, setting in self._settings().items()}
        values[_LEVEL] = self._chosen_level()
        data = file_of(values)
        stamp_schema_version(data, SETTINGS_SCHEMA_VERSION)
        try:
            write_json(Path(path), data)
        except OSError as exc:
            # The load side already surfaces failures with a dialog
            # — a read-only/locked target on save was silent (traceback to
            # stderr only), user believed the settings were saved.
            log.exception("Failed to save scan settings to %s", path)
            QMessageBox.warning(self._window, t('msg.Save_scan_settings'),
                                t('msg.Settings_not_saved', error=failure_text(exc)))

    def load(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self._window, t('msg.Load_scan_settings'), "", t('msg.JSON_filter'))
        data = self._read(path) if path else None
        if data is None:
            return
        version = _check_schema_version(data, SETTINGS_SCHEMA_VERSION, _SETTINGS_LABEL, str(path))
        unknown = unknown_settings(data)
        if unknown:
            log.warning(
                "settings (%s): %d unknown key(s) ignored: %s. "
                "Possible typo or stale field from older format.",
                path, len(unknown), unknown,
            )
        tube = str(data.get("lamp_type") or "").strip()
        known = self._choose(tube)
        if tube and not known and not self._take_the_ranges_of_another_tube(tube):
            log.warning("settings (%s): of %r, which is not in the list "
                        "— not applied", path, tube)
            return

        settings = self._settings()
        asked = values_of(data)
        absent = absent_from(asked)
        asked.pop(_TUBE, None)              # it has been seen to
        self._put(asked, settings, of_its_tube=known)
        otherwise = self._what_stands_otherwise(asked, settings, of_its_tube=known, path=path)
        parts = [t('msg.Settings_loaded', version=version),
                 t('msg.Settings_otherwise', lines="\n".join(otherwise)) if otherwise
                 else t('msg.Settings_as_in_the_file')]
        if unknown:
            parts.append(t('msg.Settings_not_read', keys=", ".join(unknown)))
        if absent:
            parts.append(t('msg.Settings_not_in_the_file', names=", ".join(
                settings[place].label if place in settings else _in_words(*_SECTIONS[place])
                for place in absent)))
        tell = QMessageBox.warning if otherwise or unknown else QMessageBox.information
        tell(self._window, t('menu.Load_scan_settings'), "\n\n".join(parts))

    def _read(self, path: str) -> Optional[Dict]:
        """What the file holds. It is taken whole or not at all: applied value
        by value, a bad one would stop halfway and leave the controls a mix of
        the file and of what stood there, with nothing to say so. None — it is
        not taken, and that is told."""
        try:
            data = read_json(Path(path))
        except RecordUnreadable as exc:
            log.exception("Failed to load settings file %s", path)
            QMessageBox.warning(self._window, t('msg.Load'), t('msg.Failed_to_load', error=failure_text(exc)))
            return None
        problems = settings_problems(data)
        if problems:
            log.warning("settings (%s): not applied — value(s) that "
                        "cannot be used: %s", path, problems)
            QMessageBox.warning(
                self._window, t('msg.Load'),
                t('msg.Settings_file_bad', keys=", ".join(problems)))
            return None
        return data

    # ── the tube of the file ──

    def _choose(self, tube: str) -> bool:
        """Choose the tube of the file, if the list has it under whatever case;
        its heater and its ranges are of that tube and of no other. (Where the
        file names none, its heater is nobody's: the one chosen keeps its
        own.)"""
        index = self._tubes.findText(tube, Qt.MatchFlag.MatchFixedString) if tube else -1
        if index < 0:
            return False
        self._tubes.setCurrentIndex(index)
        return True

    def _take_the_ranges_of_another_tube(self, tube: str) -> bool:
        """The file is of a tube the list does not have: whether its ranges
        are wanted for the one chosen. Applied without a word they put 6.9 V
        on a heater of 6.3, and 300 V on a screen of 150."""
        return QMessageBox.question(
            self._window, t('msg.Load_scan_settings'),
            t('msg.Settings_of_an_unknown_tube', tube=tube, chosen=self._tubes.currentText()),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes

    # ── its values ──

    def _put(self, asked: Mapping[Place, object], settings: Mapping[Place, _Setting], *,
             of_its_tube: bool) -> None:
        """Loading a settings file must not fire heater commands to the device
        (a card put into the fields does not either).

        What is of a tube is taken as it is written or not at all: brought to
        the limit of its field, 12.6 V asked of a heater of 6.3 put 6.9 on it.
        ``of_its_tube`` — the tube of the file is the one chosen."""
        with QSignalBlocker(self._controls[_UH][0]), QSignalBlocker(self._controls[_IH][0]):
            for place, value in asked.items():
                if place not in _OF_THE_TUBE or (of_its_tube and settings[place].takes(value)):
                    settings[place].put(value)
        self._screen_mode_is_set()

    def _what_stands_otherwise(self, asked: Mapping[Place, object], settings: Mapping[Place, _Setting], *,
                               of_its_tube: bool, path: str) -> List[str]:
        """What the file holds is one thing and what stands is another: a field
        has its range and its step, a level is offered while the data have it.
        A line of each that differs, with why."""
        lines = []
        for place, value in asked.items():
            setting = settings[place]
            stands = setting.read()
            if _is_the_same(value, stands):
                continue
            log.warning("settings (%s): %s is %r there, and stands at %r",
                        path, ".".join(place), value, stands)
            why = (setting.why(value) if of_its_tube or place not in _OF_THE_TUBE else
                   t('msg.Settings_why_heater', tube=self._tubes.currentText()))
            lines.append(t('msg.Settings_otherwise_line', what=setting.label,
                           asked=_written(value), stands=_written(stands), why=why))
        return lines
