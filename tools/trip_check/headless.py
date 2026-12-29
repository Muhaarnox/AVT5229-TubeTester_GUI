"""Qt without a screen, for the drivers of this folder.

To be imported before anything of Qt: the platform and the folder of its
fonts are read once, when the library is loaded. Without the folder the
offscreen platform has no fonts at all, and every text is measured by the
widths of an empty box.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from sim_gui_check import SYSTEM_FONT_DIRS                         # noqa: E402

if TYPE_CHECKING:
    from PySide6.QtWidgets import QApplication

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
for _folder in SYSTEM_FONT_DIRS:
    if _folder.is_dir():
        os.environ.setdefault("QT_QPA_FONTDIR", str(_folder))
        break


def application() -> QApplication:
    """The one application of the process, its texts in English."""
    from PySide6.QtWidgets import QApplication

    import i18n_setup

    i18n_setup.setup("en")
    return QApplication.instance() or QApplication([])
