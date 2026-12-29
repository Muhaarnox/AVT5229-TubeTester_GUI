"""What of the config files is not in force, and which folder of the data
cannot be reached, in the words of the window."""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

from PySide6.QtWidgets import QMessageBox, QPushButton, QWidget

from i18n_setup import t
from lm19.app_config import calibration_path, config_path, reference_models_path
from lm19.config import ConfigProblem
from lm19.label_formats import warned
from lm19.measurements import unreachable_folders

# ── module local constants ──
# A dialog says so many things of one kind; the rest is behind the sign of the
# warnings and in the log.
_LINES_OF_A_DIALOG = 12
# So many of the files that were not read are named.
_NAMED_AT_ONCE = 10


def first_lines(lines: Sequence[str]) -> List[str]:
    """What of a long list goes into a dialog, that its button stays on the
    screen."""
    return [*lines[:_LINES_OF_A_DIALOG], "…"] if len(lines) > _LINES_OF_A_DIALOG else list(lines)


def config_lines(problems: Sequence[ConfigProblem], measurements: Path) -> List[str]:
    """A paragraph for each file that is not read, and one for all the values
    that are not in force as they are written. ``measurements`` — the folder
    the measurements are read from: without its file the program goes to the
    one it comes with, and the user's are not in it."""
    said, values = [], []
    for problem in problems:
        if problem.key:
            values.append(t("msg.Config_value_not_in_force", file=problem.path.name,
                            name=problem.key, asked=problem.asked, stands=problem.stands))
            continue
        if problem.path == reference_models_path():
            said.append(t("msg.Config_no_reference_models", file=str(problem.path),
                          error=problem.why or t("msg.File_no_such_place")))
            continue
        text = (t("msg.Config_file_not_read", file=str(problem.path), error=problem.why)
                if problem.why else t("msg.Config_file_missing", file=str(problem.path)))
        if problem.path == config_path("app"):
            text += "\n" + t("msg.Config_folders_of_the_defaults", folder=str(measurements))
        if problem.path == calibration_path():
            text += "\n" + t("msg.Config_not_calibrated")
        said.append(text)
    return said + (["\n".join(first_lines(values))] if values else [])


def channel_lines(refused: Sequence[str]) -> List[str]:
    """... and one for the channels of the calibration whose corrections are
    not in force: a voltage goes to the tube uncorrected."""
    if not refused:
        return []
    return [t("msg.Config_channels_not_calibrated", file=calibration_path().name,
              channels=", ".join(" ".join(key.upper().rsplit("_", 1)) for key in refused))]


def folder_lines(folders: Sequence[Tuple[str, Path]]) -> List[str]:
    """A paragraph for each of these folders: the key of ``app.json`` that
    names it, and the folder."""
    return [t("msg.Folder_unreachable", what=t(f"msg.folder_{key}"), folder=str(folder), name=key)
            for key, folder in folders]


def not_read_text(names: Sequence[str]) -> str:
    """The files that could not be read and are left out of a table, the first
    of them by their names; empty without any."""
    if not names:
        return ""
    text = t("compare.Files_not_read", names=", ".join(names[:_NAMED_AT_ONCE]))
    if len(names) > _NAMED_AT_ONCE:
        text += "\n" + t("msg.More_in_the_log", count=len(names) - _NAMED_AT_ONCE)
    return text


def mark_what_was_not_read(button: QPushButton, label: str, help_text: str, names: Sequence[str]) -> None:
    """A button that reads a store says, for as long as it is so, that some of
    its files are missing from the table: a record that could not be read was
    gone from it without a word."""
    text = not_read_text(names)
    button.setText(warned(label) if text else label)
    button.setToolTip("\n\n".join((help_text, warned(text))) if text else help_text)


def tell_of_the_folders(parent: QWidget, *keys: str) -> None:
    """Say which of these folders of the data cannot be reached, if any: an
    empty table is no answer to the button that reads it."""
    lines = folder_lines([(key, folder) for key, folder in unreachable_folders() if key in keys])
    if lines:
        QMessageBox.warning(parent, t("msg.Load"), "\n\n".join(lines))
