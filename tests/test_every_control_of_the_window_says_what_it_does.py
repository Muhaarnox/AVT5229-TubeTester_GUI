"""Every control of the window carries a tooltip.

The panels and the dialogs have guards of their own; this one walks the
whole window as it opens -- the top row, every tab -- and the dialogs of the
files, so that a control added anywhere without its tooltip, or with a raw key
for one, is found.
The indicator of warnings, hidden while there are none, carries words of
its own until the list of the warnings takes their place.
"""
from __future__ import annotations

import importlib
import inspect
import pkgutil
from typing import Any, Callable, Dict

import pytest
from PySide6.QtWidgets import QDialog, QMenu, QMessageBox

from app import export_manager, exports, import_dialog
from tests._ui_probe import tooltip_complaints

# how each dialog of the import and of the export is opened, with all it can have
DIALOGS_OF_FILES: Dict[type, Callable[[], QDialog]] = {
    import_dialog.ImportMetaDialog: import_dialog.ImportMetaDialog,
    import_dialog.CsvImportDialog: lambda: import_dialog.CsvImportDialog(text="Ua;Ug1;Ia\n100;-8;12\n"),
    export_manager.CsvOptionsDialog: lambda: export_manager.CsvOptionsDialog(multi=True),
    export_manager.UtdExportDialog: lambda: export_manager.UtdExportDialog(note="two files"),
    export_manager.SpiceModelDialog: export_manager.SpiceModelDialog,
    export_manager.SpiceExportDialog: lambda: export_manager.SpiceExportDialog(series_labels={0: "a", 1: "b"}),
}


@pytest.fixture
def window(window: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    for name in ("question", "critical", "warning", "information"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.No))
    return window


def test_every_control_has_a_tooltip(window) -> None:
    assert tooltip_complaints(window) == []


@pytest.mark.parametrize("dialog", DIALOGS_OF_FILES, ids=lambda dialog: dialog.__name__)
def test_so_has_every_control_of_a_dialog_of_files(dialog: type) -> None:
    opened = DIALOGS_OF_FILES[dialog]()
    assert tooltip_complaints(opened, key_prefixes=("tip.", "amp.")) == []
    opened.close()


def test_those_are_all_the_dialogs_of_files() -> None:
    of_exports = [importlib.import_module(f"{exports.__name__}.{found.name}")
                  for found in pkgutil.iter_modules(exports.__path__)]
    assert set(DIALOGS_OF_FILES) == {
        found for module in (import_dialog, *of_exports)
        for _name, found in inspect.getmembers(module, inspect.isclass)
        if issubclass(found, QDialog) and found.__module__ == module.__name__}


def test_the_indicator_of_warnings_says_what_it_is_and_then_what_they_are(window) -> None:
    from i18n_setup import t
    assert window.warning_indicator.toolTip() == t("tip.Warnings_indicator")
    window.warning_indicator.tell("probe", ["a file could not be read"])
    assert window.warning_indicator.toolTip() == "a file could not be read"


def test_a_menu_shows_the_hints_of_its_items(window) -> None:
    hinted = [(menu.title(), menu.toolTipsVisible()) for menu in window.menuBar().findChildren(QMenu)
              if any(item.toolTip() != item.iconText() for item in menu.actions())]
    assert hinted and all(shown for _title, shown in hinted), hinted
