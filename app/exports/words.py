"""Why a file was not written or gives nothing to take, and how an export
went: one set of words for every place that writes a file or reads one."""
from __future__ import annotations

import errno
from typing import Optional, Sequence, Tuple, Type

from PySide6.QtWidgets import QMessageBox, QWidget

from app.model_words import fit_error_text
from i18n_setup import t
from lm19.io_utils import (
    FILE_CUT_SHORT,
    FILE_ITEM_NOT_A_RECORD,
    FILE_NOT_A_RECORD,
    FILE_NOT_JSON,
    FILE_NOT_TEXT,
    FILE_PART_NOT_A_RECORD,
    FILE_POINT_LACKS,
    FILE_POINT_NOT_A_NUMBER,
    FILE_POINT_NOT_A_RECORD,
    FILE_POINTS_NOT_A_LIST,
    FILE_WITHOUT_CURVES,
    FILE_WITHOUT_POINTS,
    FileNotTaken,
)
from lm19.label_formats import warned

# What a document or a table of the program's own may fail of: the disk, and
# data that give no figure. Anything else is a mistake of the program.
EXPORT_ERRORS: Tuple[Type[Exception], ...] = (OSError, ValueError, RuntimeError)


# Why the disk refused a file, by the number of the error: the system says it
# in English, whatever language the window is in.
_DISK_KEYS = {
    errno.EACCES: "msg.File_denied",
    errno.EPERM: "msg.File_denied",
    errno.ENOENT: "msg.File_no_such_place",
    errno.ENOSPC: "msg.File_no_room",
    errno.EINVAL: "msg.File_no_such_name",
}
# ... and why a file gives nothing to take.
FILE_FAILURE_KEYS = {
    FILE_NOT_TEXT: "msg.File_not_text",
    FILE_NOT_JSON: "msg.File_not_json",
    FILE_NOT_A_RECORD: "msg.File_not_a_record",
    FILE_WITHOUT_POINTS: "msg.File_without_points",
    FILE_ITEM_NOT_A_RECORD: "msg.File_item_not_a_record",
    FILE_POINTS_NOT_A_LIST: "msg.File_points_not_a_list",
    FILE_POINT_NOT_A_RECORD: "msg.File_point_not_a_record",
    FILE_POINT_NOT_A_NUMBER: "msg.File_point_not_a_number",
    FILE_POINT_LACKS: "msg.File_point_lacks",
    FILE_PART_NOT_A_RECORD: "msg.File_part_not_a_record",
    FILE_WITHOUT_CURVES: "msg.File_without_curves",
    FILE_CUT_SHORT: "msg.File_cut_short",
}


def failure_text(exc: Exception) -> str:
    """Why a file could not be written, for a message to the user — or why
    one gives nothing to take.

    The text of an ``OSError`` quotes the path the way Python prints a
    string — every backslash of a Windows path doubled — after a code
    of the error nobody asked for: the reason and the file are said
    plainly instead. A fitter that gave no model to write is said in the
    language of the window; any other failure says what it says.
    """
    if isinstance(exc, FileNotTaken):
        if exc.code:
            return t(FILE_FAILURE_KEYS[exc.code], **exc.said)
        if isinstance(exc.__cause__, OSError):
            exc = exc.__cause__
    if isinstance(exc, OSError) and exc.strerror:
        why = t(_DISK_KEYS[exc.errno]) if exc.errno in _DISK_KEYS else exc.strerror
        return f"{why}: {exc.filename}" if exc.filename else why
    return fit_error_text(exc)


def refusal_text(exc: Exception) -> str:
    """Why a file from outside gives nothing to take. An error no reader of
    it foresaw says nothing to the user: that one is in the log."""
    if isinstance(exc, (FileNotTaken, OSError)):
        return failure_text(exc)
    return t("msg.File_not_understood")


def tell_what_was_written(parent: Optional[QWidget], title: str, said: str, count: int,
                          errors: Sequence[str]) -> None:
    """Say how an export of several files went: ``said`` — of the ``count``
    that were written — and why others were not, each reason once: fifty files
    into a full disk have one. "Saved 0 files" is no news of a success: with
    none written it is a failure."""
    errors = list(dict.fromkeys(errors))
    if errors and not count:
        QMessageBox.critical(parent, title, "\n".join(errors))
    elif errors:
        QMessageBox.warning(parent, title, said + "\n\n" + warned("\n".join(errors)))
    elif not count:
        QMessageBox.warning(parent, title, said)
    else:
        QMessageBox.information(parent, title, said)
