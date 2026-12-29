"""Tests for app/save_recovery.py — the Retry / Save As / Close loop.

A failed measurement save used to be a dead end (critical dialog, result
in memory until the next test). The recovery loop must offer a real path
to persistence; these tests drive every branch with _ask_recovery patched
(the dialog itself is separated from the loop for exactly this reason).
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from PySide6.QtWidgets import QMessageBox

import app.save_recovery as sr
from i18n_setup import t

pytestmark = pytest.mark.usefixtures("qapp")


PAYLOAD = {"tube_type": "EL84", "_schema_version": 1, "points": []}


class TestSaveWithRecovery:

    def test_success_needs_no_dialog(self, monkeypatch, tmp_path):
        ask = MagicMock()
        monkeypatch.setattr(sr, "_ask_recovery", ask)
        target = tmp_path / "m.json"
        result = sr.save_with_recovery(None, lambda: target, PAYLOAD, "m.json")
        assert result == target
        ask.assert_not_called()

    def test_retry_calls_save_again_until_success(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sr, "_ask_recovery",
                            MagicMock(return_value=sr.RETRY))
        target = tmp_path / "m.json"
        save_fn = MagicMock(side_effect=[OSError("disk full"),
                                         OSError("disk full"), target])
        result = sr.save_with_recovery(None, save_fn, PAYLOAD, "m.json")
        assert result == target
        assert save_fn.call_count == 3

    def test_close_keeps_in_memory(self, monkeypatch):
        monkeypatch.setattr(sr, "_ask_recovery",
                            MagicMock(return_value=sr.CLOSE))
        save_fn = MagicMock(side_effect=OSError("nope"))
        result = sr.save_with_recovery(None, save_fn, PAYLOAD, "m.json")
        assert result is None
        save_fn.assert_called_once()   # no silent retry after Close

    def test_save_as_writes_payload_with_schema(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sr, "_ask_recovery",
                            MagicMock(return_value=sr.SAVE_AS))
        alt = tmp_path / "rescued.json"
        monkeypatch.setattr(sr.QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: (str(alt), "")))
        save_fn = MagicMock(side_effect=OSError("dir gone"))
        result = sr.save_with_recovery(None, save_fn, PAYLOAD, "m.json")
        assert result == alt
        data = json.loads(alt.read_text(encoding="utf-8"))
        assert data["_schema_version"] == 1     # schema survives Save As
        assert data["tube_type"] == "EL84"

    def test_save_as_cancel_returns_to_dialog(self, monkeypatch):
        ask = MagicMock(side_effect=[sr.SAVE_AS, sr.CLOSE])
        monkeypatch.setattr(sr, "_ask_recovery", ask)
        monkeypatch.setattr(sr.QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: ("", "")))
        result = sr.save_with_recovery(
            None, MagicMock(side_effect=OSError("x")), PAYLOAD, "m.json")
        assert result is None
        assert ask.call_count == 2   # cancel -> dialog shown again

    def test_save_as_failure_loops_with_new_error(self, monkeypatch, tmp_path):
        ask = MagicMock(side_effect=[sr.SAVE_AS, sr.CLOSE])
        monkeypatch.setattr(sr, "_ask_recovery", ask)
        locked = tmp_path / "no_dir" / "x.json"   # parent missing -> OSError
        monkeypatch.setattr(sr.QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: (str(locked), "")))
        result = sr.save_with_recovery(
            None, MagicMock(side_effect=OSError("primary")), PAYLOAD, "m.json")
        assert result is None
        # second dialog carries the Save-As error, not the primary one
        second = ask.call_args_list[1][0][1]
        assert "primary" not in second and "x.json" in second

    def test_type_error_propagates(self, monkeypatch):
        """Serialization bugs are programming errors — no recovery loop."""
        ask = MagicMock()
        monkeypatch.setattr(sr, "_ask_recovery", ask)
        with pytest.raises(TypeError):
            sr.save_with_recovery(
                None, MagicMock(side_effect=TypeError("not serializable")),
                PAYLOAD, "m.json")
        ask.assert_not_called()


class TestTheDialogOfAFailedSave:
    """Each button is its own answer; a dialog closed without one keeps the
    result in memory. Qt lays the buttons out by their roles, so they are
    found by their words."""

    @pytest.mark.parametrize("button, answer", [
        ("msg.Save_retry", sr.RETRY), ("msg.Save_as", sr.SAVE_AS),
        ("msg.Save_keep_memory", sr.CLOSE), (None, sr.CLOSE)],
        ids=["try again", "save as", "keep in memory", "closed"])
    def test_the_button_is_the_answer(self, monkeypatch, button, answer):
        monkeypatch.setattr(QMessageBox, "exec", lambda box: 0)
        monkeypatch.setattr(QMessageBox, "clickedButton", lambda box: None if button is None
                            else next(b for b in box.buttons() if b.text() == t(button)))
        assert sr._ask_recovery(None, "the disk is full") == answer

    def test_it_says_the_error(self, monkeypatch):
        said = []
        monkeypatch.setattr(QMessageBox, "exec", lambda box: said.append(box.text()) or 0)
        monkeypatch.setattr(QMessageBox, "clickedButton", lambda box: None)
        sr._ask_recovery(None, "the disk is full")
        assert said == [t("msg.Save_failed", error="the disk is full")]


class TestSuggestedFilename:

    @pytest.mark.parametrize("sign", list('<>:"/\\|?*') + ["\t", "\n"])
    def test_what_no_file_name_holds_is_replaced(self, monkeypatch, sign):
        """"L1/2" is an ID like another: the name went into the dialog with
        the slash in it, and that is a folder of what stands before it."""
        name = sr.suggested_filename(f"6SN7{sign}GT", f"L1{sign}2", "2026-07-02T12:30:00")
        assert sign not in name and Path(name).name == name
        offered = []
        monkeypatch.setattr(sr, "_ask_recovery", MagicMock(return_value=sr.SAVE_AS))
        monkeypatch.setattr(sr.QFileDialog, "getSaveFileName", staticmethod(
            lambda _parent, _title, name, *_a, **_k: (offered.append(name), ("", ""))[1]))
        save = MagicMock(side_effect=OSError("disk full"))
        monkeypatch.setattr(sr, "_ask_recovery", MagicMock(side_effect=[sr.SAVE_AS, sr.CLOSE]))
        sr.save_with_recovery(None, save, PAYLOAD, name)
        assert offered == [name]

    def test_windows_unsafe_chars_replaced(self):
        name = sr.suggested_filename("EL84", "L1", "2026-07-02T12:30:00")
        assert ":" not in name
        assert name.endswith(".json")
        assert name.startswith("EL84_L1_")
