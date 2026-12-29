"""A failed write is said in plain words.

The message of a failed PDF export quoted the text of the exception:
"[Errno 13] Permission denied: 'D:\\\\work\\\\report.pdf'" — a code
nobody asked for, words of another language and a path with every backslash
doubled, the way Python prints a string. It says the reason, in the language
of the window, and the file — in every window, of a file read as well.
"""

from __future__ import annotations

import ast
import errno
import json
from pathlib import Path
from typing import List

import pytest

from PySide6.QtWidgets import QApplication, QWidget

from app.exports.words import _DISK_KEYS, FILE_FAILURE_KEYS, failure_text
from i18n_setup import available_locales, t
from lm19.io_utils import FILE_FAILURES
from tests import _source_cache, _vocabulary

WINDOWS_PATH = "D:" + chr(92) + "work" + chr(92) + "report.pdf"


def _denied(path: str = WINDOWS_PATH) -> OSError:
    return PermissionError(errno.EACCES, "Permission denied", path)


class TestTheTextOfAFailure:

    def test_the_reason_in_words_and_the_file_as_it_is(self) -> None:
        text = failure_text(_denied())
        assert text == f"{t('msg.File_denied')}: {WINDOWS_PATH}"
        # the path once, its separators not doubled
        assert chr(92) * 2 not in text
        assert "Errno" not in text and "'" not in text

    def test_a_failure_without_a_file_says_its_reason(self) -> None:
        assert failure_text(OSError(errno.ENOSPC, "No space left")) == t("msg.File_no_room")
        # one there are no words for says those of the system
        assert failure_text(OSError(errno.EIO, "Input/output error")) == "Input/output error"

    def test_every_reason_has_its_words(self) -> None:
        assert set(FILE_FAILURE_KEYS) == FILE_FAILURES
        for locale in available_locales():
            texts = json.loads(_source_cache.source(f"locales/{locale}.json"))["msg"]
            for key in (*FILE_FAILURE_KEYS.values(), *_DISK_KEYS.values()):
                assert texts[key.removeprefix("msg.")], (locale, key)

    @pytest.mark.parametrize("error", [
        OSError("Cannot write PDF to 'x.pdf' (file locked)"),
        ValueError("no data to export"),
        RuntimeError("the renderer failed"),
    ])
    def test_any_other_failure_says_what_it_says(
        self, error: Exception,
    ) -> None:
        assert failure_text(error) == str(error)


class TestTheMessagesOfTheExports:
    """Every PDF export tells a failed write through this text."""

    def test_the_measurement_report(
        self, qapp: QApplication, tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import app.exports.pdf as pdf
        import app.report as report

        def broken(**kwargs: object) -> None:
            raise _denied()

        told: List[str] = []
        monkeypatch.setattr(report, "generate_pdf_report", broken)
        monkeypatch.setattr(
            pdf.QFileDialog, "getSaveFileName",
            staticmethod(lambda *a, **k: (str(tmp_path / "r.pdf"), "")))
        monkeypatch.setattr(
            pdf.QMessageBox, "critical",
            staticmethod(lambda parent, title, text: told.append(text)))
        pdf.export_pdf(
            parent=None, points=[{"ua": 1.0}], tube_type="EL84",
            lamp_id="X", lamp=None, srk_results=[], plot_widget=QWidget())
        assert told == [t("msg.PDF_error",
                          error=f"{t('msg.File_denied')}: {WINDOWS_PATH}")]

    @staticmethod
    def _quoted(tree: ast.AST) -> List[int]:
        """Where a handler of an error of the disk puts the error itself into
        a text: ``str(exc)``, or ``exc`` given to ``t()``."""
        found = []
        for handler in ast.walk(tree):
            if not isinstance(handler, ast.ExceptHandler) or handler.type is None:
                continue
            caught = {getattr(name, "id", "") for name in ast.walk(handler.type)}
            if not caught & {"OSError", "PermissionError", "EXPORT_ERRORS"}:
                continue
            found += [call.lineno for call in ast.walk(handler)
                      if _vocabulary.called(call) in {"str"} | _vocabulary.I18N
                      and any(getattr(given, "id", None) == handler.name
                              for given in (*call.args, *(word.value for word in call.keywords)))]
        return found

    def test_no_window_quotes_an_error_of_the_disk(self) -> None:
        assert [f"{rel}:{line}" for rel in _source_cache.files("app")
                for line in self._quoted(_source_cache.tree(rel))] == []

    @pytest.mark.parametrize("code, seen", [
        ("except OSError as exc:\n    box(t('k', error=str(exc)))", True),
        ("except (ValueError, OSError) as e:\n    box(t('k', error=e))", True),
        ("except EXPORT_ERRORS as exc:\n    box(str(exc))", True),
        ("except OSError as exc:\n    box(t('k', error=failure_text(exc)))", False),
        ("except ValueError as exc:\n    box(str(exc))", False)])
    def test_one_that_does_is_seen(self, code: str, seen: bool) -> None:
        assert bool(self._quoted(ast.parse(f"try:\n    f()\n{code}\n"))) is seen
